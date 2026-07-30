import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

if __name__ == '__main__':
    from ultralytics import YOLO

    # 用合成数据从头训练分割模型
    model = YOLO('yolov8n-seg.pt')
    model.train(
        data='data/dataset.yaml',
        epochs=300,
        imgsz=256,
        batch=2,            # 43 张图，batch 太大容易不稳
        device=0,
        workers=0,
        amp=False,           # 关混合精度，小数据集 + NaN 的首选
        lr0=0.001,           # 默认 0.01 对 43 张图太高
        close_mosaic=15,     # 最后 15 个 epoch 关 mosaic，稳定收敛
    )
# D:\Miniconda3\envs\cv\python.exe train.py