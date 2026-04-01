#coding:utf-8
from ultralytics import YOLO

# 加载模型
model = YOLO("yolov8n.pt")  # 加载预训练模型
# Use the model
if __name__ == '__main__':
    
    results = model.train(
        data='datasets/GarbageSorting/data.yaml', 
        epochs=300,      # 稍微增加轮数
        batch=16,        # 尝试增加 batch size (如果报错显存不足，就改回 8 或 4)
        imgsz=640,       # 确保输入尺寸标准
        patience=50      # 早停机制，防止过拟合
    )



