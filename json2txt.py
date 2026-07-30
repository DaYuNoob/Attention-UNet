import json
import os


import math


def line_to_polygon(p1, p2, half_width):
    """把 2 点线段扩展成 4 点细条带多边形"""
    x1, y1 = p1
    x2, y2 = p2
    dx = x2 - x1
    dy = y2 - y1
    length = math.hypot(dx, dy)
    if length == 0:
        length = 1
    # 单位法向量（垂直方向）
    nx = -dy / length * half_width
    ny =  dx / length * half_width
    # 4 个角点：顺时针或逆时针
    return [
        (x1 + nx, y1 + ny),
        (x1 - nx, y1 - ny),
        (x2 - nx, y2 - ny),
        (x2 + nx, y2 + ny),
    ]


def labelme_to_yolo(json_path, output_dir, class_list, line_width=10):
    """LabelMe JSON → YOLO 分割 txt"""
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    img_w = data['imageWidth']
    img_h = data['imageHeight']

    txt_name = os.path.splitext(os.path.basename(json_path))[0] + '.txt'
    txt_path = os.path.join(output_dir, txt_name)

    with open(txt_path, 'w', encoding='utf-8') as f:
        for shape in data['shapes']:
            label = shape['label']
            if label not in class_list:
                continue
            class_id = class_list.index(label)

            points = shape['points']
            if shape['shape_type'] == 'rectangle':
                x1, y1 = points[0]
                x2, y2 = points[1]
                x_center = ((x1 + x2) / 2) / img_w
                y_center = ((y1 + y2) / 2) / img_h
                w = abs(x2 - x1) / img_w
                h = abs(y2 - y1) / img_h
                f.write(f"{class_id} {x_center:.6f} {y_center:.6f} {w:.6f} {h:.6f}\n")

            elif shape['shape_type'] == 'line':
                # 2 点线段 → 扩展为 4 点细条带，让 YOLO 识别为分割
                half = line_width / 2
                poly = line_to_polygon(points[0], points[1], half)
                norm_points = []
                for x, y in poly:
                    norm_points.append(f"{x / img_w:.6f}")
                    norm_points.append(f"{y / img_h:.6f}")
                f.write(f"{class_id} {' '.join(norm_points)}\n")

            elif shape['shape_type'] in ('polygon', 'linestrip'):
                # 多边形/折线（≥3 点）：直接保留所有顶点
                norm_points = []
                for x, y in points:
                    norm_points.append(f"{x / img_w:.6f}")
                    norm_points.append(f"{y / img_h:.6f}")
                f.write(f"{class_id} {' '.join(norm_points)}\n")


# 批量转换 labels/train 和 labels/val 下的所有 JSON
if __name__ == '__main__':
    class_list = ['1', '2']  # 你的类别列表

    # 要处理的目录列表
    label_dirs = ['./data/labels/train', './data/labels/val']

    for label_dir in label_dirs:
        if not os.path.isdir(label_dir):
            print(f"[跳过] 目录不存在: {label_dir}")
            continue

        output_dir = label_dir  # txt 文件输出到和 json 相同的目录
        json_files = [f for f in os.listdir(label_dir) if f.endswith('.json')]

        print(f"[处理] {label_dir} ({len(json_files)} 个文件)")
        for fname in json_files:
            json_path = os.path.join(label_dir, fname)
            try:
                labelme_to_yolo(json_path, output_dir, class_list)
                os.remove(json_path)  # 转换成功后删除原 json 文件
            except Exception as e:
                print(f"  [错误] {fname}: {e}")

    print("全部转换完成！")
