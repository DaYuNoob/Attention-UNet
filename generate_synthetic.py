"""
六边形零件合成数据生成器
========================
生成不规则六边形零件的合成图像及 YOLO 分割标注。
每张图像 256×256，包含 1 个随机位置/旋转/颜色的六边形。
"""

import os
import math
import random
import numpy as np
import cv2
from pathlib import Path
from tqdm import tqdm

# ======================== 配置参数 ========================
CONFIG = {
    # 输出设置
    'output_dir': 'synthetic_data',
    'num_train': 3000,
    'num_val': 1000,
    'image_size': 256,

    # 六边形几何参数
    # 六条边的比例: 4.3 : 5 : 2 : 4.1 : 4 : 3
    # edge[2]（2.0）和 edge[3]（4.1）相互垂直
    'edge_ratios': [4.3, 5.0, 2.0, 4.1, 4.0, 3.0],
    'longest_diagonal': 9.5,          # 参考物理尺寸
    'hex_scale_in_image': (0.45, 0.65),  # 六边形占图像的比例范围

    # 外观参数
    'color_range': (180, 240),        # RGB 每通道范围（银白色系）
    'bg_type_weights': [0.35, 0.35, 0.3],  # [纯色, 渐变, 纹理] 权重

    # 后处理参数
    'noise_prob': (0.005, 0.025),     # 椒盐噪声概率
    'blur_kernel': (1, 5),            # 高斯模糊核大小
    'brightness': (0.7, 1.3),         # 亮度调整
    'contrast': (0.7, 1.3),           # 对比度调整

    # 随机种子
    'seed': 42,
}


# ======================== 六边形几何 ========================
# ── 严格代数构造 ──
#
# 六条边 CCW: e₀, e₁, e₂, e₃, e₄, e₅
# 对边平行: e₀∥e₃, e₁∥e₄, e₂∥e₅
# 转向角（外角，即两邻边方向角之差）：
#   α₀=45°, α₁=45°, α₂=90°, α₃=45°, α₄=45°, α₅=90°   (∑=360°)
#
# 效果：
#   - e₀(0°) ⟂ e₂(90°)     → e₂⟂e₃ 自动成立 (e₃=180°)
#   - e₁与e₂内角=180°−45°=135°
#   - e₄与e₃内角=180°−45°=135°
#
# 闭合（∑e_i=0）：
#   x: L₀ + L₁·cos45° − L₃ − L₄·cos45° = 0 → L₃ − L₀ = (L₁−L₄)·√2/2
#   y: L₂ + L₁·sin45° − L₅ − L₄·sin45° = 0 → L₅ − L₂ = (L₁−L₄)·√2/2
#
# L₁=5, L₄=4 固定，其余自动解出（保持 (rᵢ+rᵢ₊₃)/2 = r 的总长）


def generate_hexagon_vertices(edge_ratios):
    """
    生成凸六边形顶点。
    对边严格平行；e₁-e₂ 内角 135°；e₄-e₃ 内角 135°；e₂ ⟂ e₃。
    边长 L₁=5, L₄=4 固定，其余由闭合方程确定。
    """
    r = np.array(edge_ratios, dtype=float)

    SQRT2_2 = math.sqrt(2) / 2       # sin 45° = cos 45°
    d14 = r[1] - r[4]                # L₁ − L₄ = 1.0

    # ── 精确闭合 ──
    # L₃ − L₀ = d₁₄·√2/2 → L₃ > L₀ ✓ (凸)
    # L₅ − L₂ = d₁₄·√2/2 → L₅ > L₂ ✓ (凸)
    # 保持总对边长度与目标一致: L₀+L₃ = r₀+r₃, L₂+L₅ = r₂+r₅
    L0 = (r[0] + r[3] - d14 * SQRT2_2) / 2
    L3 = L0 + d14 * SQRT2_2
    L2 = (r[2] + r[5] - d14 * SQRT2_2) / 2
    L5 = L2 + d14 * SQRT2_2

    L = np.array([L0, r[1], L2, L3, r[4], L5], dtype=float)

    # ── 六条边方向（CCW 递增） ──
    dirs_deg = [0.0, 45.0, 90.0, 180.0, 225.0, 270.0]
    dirs = [math.radians(d) for d in dirs_deg]

    # ── 放顶点，完美闭合 ──
    verts = np.zeros((6, 2))
    for i in range(6):
        nxt = (i + 1) % 6
        verts[nxt] = (verts[i, 0] + L[i] * math.cos(dirs[i]),
                      verts[i, 1] + L[i] * math.sin(dirs[i]))

    verts -= verts.mean(axis=0)
    return verts


def rotate_vertices(vertices, angle_deg):
    """旋转顶点（逆时针，角度制）。"""
    theta = np.radians(angle_deg)
    c, s = np.cos(theta), np.sin(theta)
    rot = np.array([[c, -s], [s, c]])
    return vertices @ rot.T


def perturb_vertices(vertices, magnitude=0.015):
    """给顶点加微小随机扰动，增加形状多样性。"""
    noise = np.random.normal(0, magnitude, vertices.shape)
    result = vertices + noise
    result -= result.mean(axis=0)
    return result


def edges_distance(vertices, i, j):
    """
    计算两条平行对边 edge[i] 和 edge[j] 之间的垂直距离。
    取 edge[j] 的两个端点到 edge[i] 所在直线的距离的平均值。
    """
    a = vertices[i]
    b = vertices[(i + 1) % len(vertices)]
    edge_vec = b - a
    edge_len = math.hypot(edge_vec[0], edge_vec[1])
    if edge_len < 1e-9:
        return 0.0
    # edge[i] 的单位法向量
    nx = -edge_vec[1] / edge_len
    ny = edge_vec[0] / edge_len
    # edge[j] 的两个端点到 edge[i] 所在直线的有向距离
    p1 = vertices[j]
    p2 = vertices[(j + 1) % len(vertices)]
    d1 = abs((p1[0] - a[0]) * nx + (p1[1] - a[1]) * ny)
    d2 = abs((p2[0] - a[0]) * nx + (p2[1] - a[1]) * ny)
    return (d1 + d2) / 2.0


# ======================== 背景生成 ========================
def generate_background(size, bg_type=None):
    """生成随机背景（纯色 / 渐变 / 纹理）。"""
    if bg_type is None:
        bg_type = random.choices(
            ['solid', 'gradient', 'texture'],
            weights=CONFIG['bg_type_weights']
        )[0]

    if bg_type == 'solid':
        color = np.random.randint(80, 230, 3)
        bg = np.full((size, size, 3), color, dtype=np.uint8)
        bg = np.clip(bg.astype(int) + np.random.randint(-8, 8, (size, size, 3)), 0, 255).astype(np.uint8)

    elif bg_type == 'gradient':
        c1 = np.random.randint(60, 220, 3).astype(float)
        c2 = np.random.randint(60, 220, 3).astype(float)
        direction = random.choice(['h', 'v', 'd'])
        bg = np.zeros((size, size, 3), dtype=np.float32)
        for i in range(size):
            for j in range(size):
                if direction == 'h':
                    t = i / size
                elif direction == 'v':
                    t = j / size
                else:
                    t = (i + j) / (2 * size)
                bg[j, i] = c1 * (1 - t) + c2 * t
        bg = np.clip(bg + np.random.randint(-5, 5, bg.shape), 0, 255).astype(np.uint8)

    elif bg_type == 'texture':
        bg = np.random.randint(90, 190, (size, size, 3)).astype(np.uint8)
        freq = random.randint(2, 6)
        xx, yy = np.meshgrid(np.arange(size), np.arange(size))
        pattern = np.sin(2 * np.pi * xx / size * freq + random.random() * np.pi)
        pattern *= np.sin(2 * np.pi * yy / size * freq + random.random() * np.pi)
        pattern = (pattern * 12).astype(np.int16)
        bg = np.clip(bg.astype(int) + pattern[:, :, None], 0, 255).astype(np.uint8)

    return bg


# ======================== 外观绘制 ========================
def generate_hexagon_color():
    """生成银白色系工业零件颜色，加上轻微金属质感变化。"""
    base = np.random.randint(
        CONFIG['color_range'][0],
        CONFIG['color_range'][1],
        3
    )
    return base


def draw_hexagon(canvas, vertices, color):
    """在画布上绘制带纹理的六边形。"""
    pts = vertices.astype(np.int32).reshape(-1, 1, 2)

    # 创建 mask
    mask = np.zeros(canvas.shape[:2], dtype=np.uint8)
    cv2.fillPoly(mask, [pts], 255)

    # 填充底色
    cv2.fillPoly(canvas, [pts], color.tolist())

    # 加随机纹理（模拟金属表面）
    grain = np.random.randint(-10, 10, canvas.shape[:2]).astype(np.int16)
    for c in range(3):
        ch = canvas[:, :, c].astype(np.int16)
        ch[mask > 0] = np.clip(ch[mask > 0] + grain[mask > 0], 0, 255)
        canvas[:, :, c] = ch.astype(np.uint8)

    # 边缘暗线（模拟轮廓阴影）
    edge_color = np.clip(color * 0.55, 0, 255).astype(np.uint8).tolist()
    cv2.polylines(canvas, [pts], True, edge_color, 1)


# ======================== 后处理 ========================
def apply_post_processing(img):
    """添加噪声、模糊和光照变化，模拟工业相机效果。"""
    # 椒盐噪声
    prob = random.uniform(*CONFIG['noise_prob'])
    noise_mask = np.random.random(img.shape[:2])
    salt = noise_mask > (1 - prob / 2)
    pepper = noise_mask < prob / 2
    for c in range(3):
        img[salt, c] = np.random.randint(210, 256)
        img[pepper, c] = np.random.randint(0, 30)

    # 高斯模糊
    k = random.randint(*CONFIG['blur_kernel'])
    if k % 2 == 0:
        k += 1
    if k > 1:
        img = cv2.GaussianBlur(img, (k, k), 0)

    # 亮度 & 对比度
    alpha = random.uniform(*CONFIG['contrast'])
    beta = random.uniform(*CONFIG['brightness'])
    # 用 convertScaleAbs 同时调亮度和对比度
    img = cv2.convertScaleAbs(img, alpha=alpha, beta=(beta - 1) * 128)

    return img


# ======================== 标注生成 ========================
def vertices_to_yolo_label(vertices, img_size):
    """多边形顶点 → YOLO 分割标注字符串（归一化坐标）。"""
    normalized = vertices / img_size
    parts = [f"{v[0]:.6f} {v[1]:.6f}" for v in normalized]
    return "0 " + " ".join(parts)


# ======================== 单张生成 ========================
def generate_sample(config):
    """生成一张合成样本（图像 + 标注字符串）。"""
    size = config['image_size']

    # ── 物理尺寸 → 像素 ──
    # 主约束: distance(edge[0]=4.3, edge[3]=4.1) = 4.9（对边平行，间距 4.9）
    # 次约束: longest_diagonal ≈ 9.5
    fill = random.uniform(*config['hex_scale_in_image'])
    px_per_unit = size * fill / 9.5      # 以 longest_diag 为基准
    target_dist_03 = 4.9 * px_per_unit   # edge[0] 与 edge[3] 的像素距离

    # 1. 生成顶点（边长比例近似，对边严格平行，edge[2]⟂edge[3]）
    vertices = generate_hexagon_vertices(config['edge_ratios'])

    # 2. 缩放到：distance(edge[0], edge[3]) = target_dist_03 像素
    current_dist = edges_distance(vertices, 0, 3)
    if current_dist > 0:
        vertices *= target_dist_03 / current_dist

    # 此时 longest_diagonal ≈ 9.5 * px_per_unit（自动近似满足）

    # 3. 随机旋转 + 微小扰动
    vertices = rotate_vertices(vertices, random.uniform(0, 360))
    vertices = perturb_vertices(vertices)

    # 4. 放入图像
    min_xy = vertices.min(axis=0)
    max_xy = vertices.max(axis=0)
    margin = 5
    tx = random.uniform(margin - min_xy[0], size - margin - max_xy[0])
    ty = random.uniform(margin - min_xy[1], size - margin - max_xy[1])
    vertices[:, 0] += tx
    vertices[:, 1] += ty

    # 5. 生成背景和前景
    img = generate_background(size)
    color = generate_hexagon_color()
    draw_hexagon(img, vertices, color)

    # 6. 后处理
    img = apply_post_processing(img)

    # 7. 标注
    label = vertices_to_yolo_label(vertices, size)

    return img, label


# ======================== 可视化验证 ========================
def visualize_samples(config, num=5):
    """生成并显示几张样本，快速验证效果。"""
    print(f"\n生成 {num} 张样本用于预览...")
    for i in range(num):
        img, label = generate_sample(config)
        # 解析 label 坐标，画回图像上验证
        parts = label.strip().split()
        coords = [float(x) for x in parts[1:]]
        pts = []
        for j in range(0, len(coords), 2):
            px = int(coords[j] * config['image_size'])
            py = int(coords[j + 1] * config['image_size'])
            pts.append([px, py])
        pts = np.array(pts, dtype=np.int32)

        viz = img.copy()
        cv2.polylines(viz, [pts], True, (0, 255, 0), 2)
        for p in pts:
            cv2.circle(viz, tuple(p), 2, (0, 0, 255), -1)
        cv2.imwrite(f'preview_{i:02d}.jpg', viz)

    print(f"预览图已保存为 preview_00.jpg ~ preview_{num-1:02d}.jpg")
    print("请打开查看，确认效果后调整 CONFIG 参数。")


# ======================== 主流程 ========================
def main():
    config = CONFIG
    random.seed(config['seed'])
    np.random.seed(config['seed'])

    # 生成 5 张预览
    visualize_samples(config, num=5)

    # 直接批量生成
    print(f"\n--- 开始生成数据集 ---")
    print(f"  训练集: {config['num_train']} 张")
    print(f"  验证集: {config['num_val']} 张")

    output_dir = Path(config['output_dir'])

    for split, num in [('train', config['num_train']), ('val', config['num_val'])]:
        img_dir = output_dir / 'images' / split
        label_dir = output_dir / 'labels' / split
        img_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)

        print(f"\n生成 {split} 集 ({num} 张)...")
        for i in tqdm(range(num)):
            img, label = generate_sample(config)
            name = f'{split}_{i:06d}'
            cv2.imwrite(str(img_dir / f'{name}.jpg'), img)
            with open(label_dir / f'{name}.txt', 'w', encoding='utf-8') as f:
                f.write(label + '\n')

    # 生成 dataset.yaml
    yaml_content = f"""path: {output_dir.absolute().as_posix()}
train: images/train
val: images/val
nc: 1
names: ['hexagon']
"""
    with open(output_dir / 'dataset.yaml', 'w', encoding='utf-8') as f:
        f.write(yaml_content)

    print(f"\n完成！数据保存至 {output_dir}/")
    print(f"  images/train/  — {config['num_train']} 张训练图像")
    print(f"  images/val/    — {config['num_val']} 张验证图像")
    print(f"  labels/train/  — {config['num_train']} 个标注文件")
    print(f"  labels/val/    — {config['num_val']} 个标注文件")
    print(f"  dataset.yaml   — 数据集配置文件")


if __name__ == '__main__':
    main()
