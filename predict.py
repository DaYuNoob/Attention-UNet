import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

if __name__ == '__main__':
    from ultralytics import YOLO

    model = YOLO('runs/segment/train/weights/best.pt')
    results = model.predict(
        source='data/images/val',  # 合成数据验证集
        save=True,
        conf=0.25,
        show_boxes=True,
        show_conf=True,
    )

    # D:\Miniconda3\envs\cv\python.exe predict.py
