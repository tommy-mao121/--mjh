from ultralytics import YOLO
import multiprocessing

if __name__ == '__main__':
    multiprocessing.freeze_support()

    # 自动下载官方完好的 YOLOv8m 模型
    model = YOLO("yolov8m.pt")

    # 开始从头训练（干净！清爽！不报错！）
    model.train(
        # 你的数据集路径（绝对正确）
        data=r"D:\学习\上大\学习\通信学院\大三春\嵌入式系统项目设计\算法\crack-seg\crack-seg\data.yaml",
        
        epochs=100,        # 你要的 100 轮
        imgsz=640,         # 高清训练
        batch=4,           # 4060 笔记本最优
        workers=2,
        device=0,
        amp=True,          # 加速训练
        lr0=0.0005,
        cos_lr=True,
        patience=50,
        augment=True,      # 数据增强（精度更高）
        cache="ram",       # 内存加速
        plots=True
    )