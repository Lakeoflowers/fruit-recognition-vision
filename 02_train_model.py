import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
import os
import time

# ==========================================
# 1. 核心训练逻辑定义
# ==========================================
def train_model():
    # 自动检测 CUDA，天选3 必须使用 cuda 以发挥 3060 性能
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🚀 正在使用设备: {device}")

    # 路径配置
    DATA_ROOT = r'E:\fruit project\data' 
    TRAIN_DIR = os.path.join(DATA_ROOT, 'train')
    VAL_DIR = os.path.join(DATA_ROOT, 'val')

    # 数据增强：针对 1.2 万张实拍图进行鲁棒性优化
    data_transforms = {
        'train': transforms.Compose([
            transforms.RandomResizedCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),      # 随机旋转应对不同拍摄角度
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3), # 模拟不同光照环境
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]) # ImageNet 标准归一化
        ]),
        'val': transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
    }

    # 加载数据集
    image_datasets = {
        'train': datasets.ImageFolder(TRAIN_DIR, data_transforms['train']),
        'val': datasets.ImageFolder(VAL_DIR, data_transforms['val'])
    }

    # 【方案2关键】Windows下使用 num_workers>0 必须配合 if __name__ == '__main__':
    dataloaders = {
        'train': torch.utils.data.DataLoader(image_datasets['train'], batch_size=32, shuffle=True, num_workers=2),
        'val': torch.utils.data.DataLoader(image_datasets['val'], batch_size=32, shuffle=False, num_workers=2)
    }

    dataset_sizes = {x: len(image_datasets[x]) for x in ['train', 'val']}
    class_names = image_datasets['train'].classes
    print(f"✅ 成功加载 {len(class_names)} 个类别: {class_names}")
    print(f"📊 训练样本: {dataset_sizes['train']} 张, 验证样本: {dataset_sizes['val']} 张")

    # 初始化 MobileNetV2 模型
    model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)

    # 【深度强化】解锁所有层进行微调，让模型学习更深层的果蔬特征
    for param in model.parameters():
        param.requires_grad = True 

    # 修改分类头输出为 12 类
    num_ftrs = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(num_ftrs, len(class_names))
    model = model.to(device) # 将模型移至 RTX 3060

    # 设置损失函数和学习率 (微调建议使用较小的学习率 1e-4)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.0001) 

    # 开启训练
    epochs = 20 # 20 轮深度迭代，确保苹果和香蕉特征固化
    print(f"\n🔥 开启 GPU 深度强化训练 (共 {epochs} 轮)...")

    for epoch in range(epochs):
        start_time = time.time()
        
        for phase in ['train', 'val']:
            if phase == 'train':
                model.train()
            else:
                model.eval()

            running_loss = 0.0
            running_corrects = 0

            for inputs, labels in dataloaders[phase]:
                inputs, labels = inputs.to(device), labels.to(device)
                optimizer.zero_grad()

                with torch.set_grad_enabled(phase == 'train'):
                    outputs = model(inputs)
                    _, preds = torch.max(outputs, 1)
                    loss = criterion(outputs, labels)
                    
                    if phase == 'train':
                        loss.backward()
                        optimizer.step()

                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)

            epoch_loss = running_loss / dataset_sizes[phase]
            epoch_acc = running_corrects.double() / dataset_sizes[phase]
            
            print(f'Epoch {epoch+1}/{epochs} [{phase}] Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}')

        print(f"⏱️ 本轮耗时: {time.time() - start_time:.1f} 秒")

    # 保存训练好的新模型
    torch.save(model.state_dict(), 'fruit_model.pth')
    print("\n✨ 模型训练完成并已保存为 fruit_model.pth")

# ==========================================
# 2. Windows 多进程启动入口 (必须包含)
# ==========================================
if __name__ == '__main__':
    train_model()