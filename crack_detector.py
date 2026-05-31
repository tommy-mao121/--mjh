# crack_detector.py  你的算法核心！
from ultralytics import YOLO
import cv2

# 加载模型（只加载一次）
model = YOLO("best.pt")

# 给上位机调用的函数
def detect_image(image):
    """
    上位机传入图片 → 我返回检测好的图片
    :param image: OpenCV 图片格式
    :return: 画好框的图片
    """
    results = model(image)
    img_detected = results[0].plot()
    return img_detected