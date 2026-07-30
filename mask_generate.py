import os
import cv2
import numpy as np
from ultralytics import YOLO

# ============ 配置 ============
VIDEO_DIR = "unet_data"                                          # 视频所在目录
IMAGE_DIR = "unet_data/images"                                   # 抽帧图像输出
MASK_DIR = "unet_data/masks"                                     # 掩码标签输出
MODEL_PATH = r"runs/segment/train/weights/best.pt"             # 训练好的分割模型
TARGET_FRAMES = 5000                                             # 目标总帧数
CONF_THRESHOLD = 0.25                                            # 置信度阈值
# =============================


def count_frames(video_path: str) -> int:   # 函数注解，告诉阅读者这个函数传入的是字符串，输出整形，方便维护
    """统计视频总帧数（逐帧读取，不依赖 codec 元数据）"""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return 0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))  # 从视频的元数据（文件头信息）里读取总帧数
    if total > 0:   
        cap.release()   #释放视频资源（关闭文件）
        return total
    # 元数据返回 0，退化为逐帧计数
    total = 0
    while True:
        ret, _ = cap.read()
        if not ret:
            break
        total += 1#
    cap.release()
    return total


def scan_videos(video_dir: str) -> list[dict]:
    """扫描视频文件，返回每个视频的信息"""
    video_files = [
        f for f in os.listdir(video_dir)
        if f.lower().endswith((".mp4", ".avi", ".mov", ".mkv"))
    ]   # 获取每一个视频路径 
    if not video_files:
        raise FileNotFoundError(f"目录 {video_dir} 下没有找到视频文件")
    videos = []
    for vf in sorted(video_files):  # 按文件名排序，保证处理顺序一致
        vpath = os.path.join(video_dir, vf)
        total = count_frames(vpath)
        if total == 0:
            print(f"  跳过空视频: {vf}")
            continue
        cap = cv2.VideoCapture(vpath)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0 #读取视频的帧率（每秒多少帧）,如果为0或负数，默认30
        cap.release()
        videos.append({"name": vf, "frames": total, "fps": fps})
    if not videos:
        raise RuntimeError("所有视频均为空或无法读取")
    return videos


def extract_frames_and_generate_masks():
    """从视频均匀抽帧并用训练好的模型生成掩码标签"""

    # 加载训练好的分割模型
    model = YOLO(MODEL_PATH)
    print(f"模型加载完成: {MODEL_PATH}")
    print(f"类别: {model.names}\n")

    # 扫描视频
    videos = scan_videos(VIDEO_DIR)
    total_all_frames = sum(v["frames"] for v in videos)
    print(f"找到 {len(videos)} 个视频, 共 {total_all_frames} 帧:\n")
    for v in videos:
        print(f"  {v['name']} — {v['frames']} 帧, {v['fps']:.1f} fps")

    # 按比例分配每个视频的抽帧数，用 float step 避免取整导致全部抽取
    for v in videos:
        v["target"] = max(1, round(TARGET_FRAMES * v["frames"] / total_all_frames)) #四舍五入，让结果变成整数（帧数只能是整数）
        v["step"] = v["frames"] / v["target"]  # 浮点步长，如 1.27

    # 修正总数漂移
    actual_total = sum(v["target"] for v in videos) # 当前分配的实际总抽帧数
    videos_sorted = sorted(videos, key=lambda v: v["target"], reverse=True) # 按 target（计划抽帧数）从大到小排序，优先调整抽帧数多的视频，让调整更集中
    delta = TARGET_FRAMES - actual_total
    for i in range(abs(delta)):
        idx = i % len(videos_sorted)    #循环取每个视频（从抽帧最多的开始）
        new_val = videos_sorted[idx]["target"] + (1 if delta > 0 else -1)   # 将修正次数平摊到每个视频上
        if new_val < 1:
            continue  # 保证每个视频至少抽 1 帧
        videos_sorted[idx]["target"] = new_val
        videos_sorted[idx]["step"] = (
            videos_sorted[idx]["frames"] / videos_sorted[idx]["target"]
        )

    print(f"\n计划抽帧约 {sum(v['target'] for v in videos)} 张:\n")

    # 创建输出目录
    os.makedirs(IMAGE_DIR, exist_ok=True)
    os.makedirs(MASK_DIR, exist_ok=True)

    total_saved = 0
    frame_counter = 0  # 全局编号，保证图像和掩码文件名一一对应

    for v in videos:
        video_path = os.path.join(VIDEO_DIR, v["name"])
        cap = cv2.VideoCapture(video_path)
        total_frames = v["frames"]
        step = v["step"]
        target = v["target"]

        # 预计算要抽取的帧索引（浮点步长 → 均匀分布）
        sample_indices = set(
            int(i * step) for i in range(target)
        )
        print(f"[{v['name']}] 步长={step:.2f}, 目标 ~{target} 张")

        saved = 0
        frame_idx = 0

        while True:
            ret, frame = cap.read() # 读一帧
            if not ret:
                break

            if frame_idx not in sample_indices:
                frame_idx += 1
                continue
            frame_idx += 1

            # 用训练好的模型做分割推理
            results = model(frame, conf=CONF_THRESHOLD, verbose=False)
            mask = extract_best_mask(results, frame.shape[:2])

            if mask is not None:
                # 保存原图和掩码，同名不同目录
                fname = f"{frame_counter:06d}.png"
                img_path = os.path.join(IMAGE_DIR, fname)
                msk_path = os.path.join(MASK_DIR, fname)
                cv2.imwrite(img_path, frame)
                cv2.imwrite(msk_path, mask)
                saved += 1
                frame_counter += 1

            # 进度
            if len(sample_indices) > 0 and saved % max(1, target // 20) == 0:
                print(f"  进度: {frame_idx}/{total_frames} 帧, 已保存 {saved} 张")

        cap.release()
        total_saved += saved
        print(f"[{v['name']}] 完成: 共保存 {saved} 张\n")

    print(f"全部完成！共 {total_saved} 张")
    print(f"  图像: {os.path.abspath(IMAGE_DIR)}")
    print(f"  掩码: {os.path.abspath(MASK_DIR)}")


def extract_best_mask(results, frame_shape) -> np.ndarray | None:
    """
    从分割结果中提取置信度最高的那个目标的二值掩码。
    返回 (H, W) uint8 数组，255=前景，0=背景；无目标时返回 None。
    """
    if results[0].masks is None:
        return None

    h, w = frame_shape
    masks_data = results[0].masks.data.cpu().numpy()
    confs = results[0].boxes.conf.cpu().numpy() if results[0].boxes is not None else None

    best_mask = None
    best_score = -1.0

    for i, m in enumerate(masks_data):
        conf = float(confs[i]) if confs is not None and i < len(confs) else 0.0
        m_resized = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
        area = np.sum(m_resized)
        # 综合评分：置信度优先，面积辅助
        score = conf * 1_000_000 + area
        if score > best_score:
            best_score = score
            best_mask = m_resized

    if best_mask is None:
        return None

    return (best_mask * 255).astype(np.uint8)


if __name__ == "__main__":
    extract_frames_and_generate_masks()


