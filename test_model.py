import tkinter as tk
from tkinter import filedialog
import cv2
from PIL import Image, ImageTk
from ultralytics import YOLO

# 加载你训练好的100轮最佳模型
model = YOLO("runs/detect/train/weights/best.pt")

class CrackGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("裂纹检测上位机")
        self.root.geometry("900x700")

        # 标题
        tk.Label(root, text="建筑裂纹智能检测上位机", font=("微软雅黑", 16)).pack(pady=10)

        # 按钮区
        frame_btn = tk.Frame(root)
        frame_btn.pack(pady=5)

        tk.Button(frame_btn, text="上传图片检测", command=self.load_image, 
                  width=15, height=2, font=("微软雅黑",11)).grid(row=0,column=0,padx=10)
        
        tk.Button(frame_btn, text="摄像头实时检测", command=self.camera_detect, 
                  width=15, height=2, font=("微软雅黑",11)).grid(row=0,column=1,padx=10)

        tk.Button(frame_btn, text="清空显示", command=self.clear_label, 
                  width=12, height=2, font=("微软雅黑",11)).grid(row=0,column=2,padx=10)

        # 图片显示标签
        self.label_show = tk.Label(root, bg="#f0f0f0")
        self.label_show.pack(pady=20)

    # 上传本地图片 + 检测
    def load_image(self):
        path = filedialog.askopenfilename(
            filetypes=[("图片文件","*.jpg *.png *.jpeg *.bmp")]
        )
        if not path:
            return
        
        # 推理
        res = model(path)[0]
        img_res = res.plot()

        # 转RGB
        img_rgb = cv2.cvtColor(img_res, cv2.COLOR_BGR2RGB)
        img_pil = Image.fromarray(img_rgb)
        # 缩放适配窗口
        img_pil = img_pil.resize((800, 550), Image.Resampling.LANCZOS)
        self.tk_img = ImageTk.PhotoImage(img_pil)
        self.label_show.config(image=self.tk_img)

    # 摄像头实时检测
    def camera_detect(self):
        cap = cv2.VideoCapture(0)
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            res = model(frame)[0]
            frame = res.plot()
            cv2.imshow("实时裂纹检测 - 按q退出", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        cap.release()
        cv2.destroyAllWindows()

    # 清空画面
    def clear_label(self):
        self.label_show.config(image="")

if __name__ == "__main__":
    root = tk.Tk()
    app = CrackGUI(root)
    root.mainloop()