import torch
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import os

# 1. 路径设置 (请确保路径和你电脑上一致)
TRAIN_PATH = r'E:\fruit project\data\train'

# 2. 定义预处理流程 (缩放、转张量、归一化)
data_transform = transforms.Compose([
    transforms.Resize((224, 224)), # 统一缩放成模型需要的大小
    transforms.ToTensor(),         # 转为 PyTorch 张量
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]) # 归一化
])

# 3. 加载数据集
try:
    train_dataset = datasets.ImageFolder(root=TRAIN_PATH, transform=data_transform)
    
    # 打印基础信息
    print(f" ✅  数据加载成功！")
    print(f"种类数量: {len(train_dataset.classes)}")
    print(f"类别名字: {train_dataset.classes}")
    print(f"训练集总图片数: {len(train_dataset)}")

    # 4. 预览一张图片
    # 注意：归一化后的图直接看会偏色，我们简单反处理一下
    img, label = train_dataset[0]
    img = img.permute(1, 2, 0).numpy() # 转为 [H, W, C] 格式
    
    plt.imshow(img)
    plt.title(f"Class: {train_dataset.classes[label]}")
    plt.axis('off')
    plt.show()

except Exception as e:
    print(f" ❌  加载失败，请检查路径。错误原因: {e}")