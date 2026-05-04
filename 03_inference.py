import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import matplotlib.pyplot as plt
import os

# ==========================================
# 1. 基础配置
# ==========================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 类别路径 (请确保与训练时一致)
DATA_ROOT = r'E:\fruit project\data' 
TRAIN_DIR = os.path.join(DATA_ROOT, 'train')
class_names = sorted(os.listdir(TRAIN_DIR))

# ==========================================
# 2. 加载模型大脑
# ==========================================
def load_model(model_path):
    model = models.mobilenet_v2(pretrained=False)
    num_ftrs = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(num_ftrs, len(class_names))
    
    # 加载训练好的权重
    model.load_state_dict(torch.load(model_path, map_location=device))
    model = model.to(device)
    model.eval()
    return model

# ==========================================
# 3. 诊断式识别 (输出前5个最像的结果)
# ==========================================
def predict_top5(image_path, model):
    # 保持与训练一致的预处理
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    img = Image.open(image_path).convert('RGB')
    img_tensor = transform(img).unsqueeze(0).to(device)
    
    with torch.no_grad():
        outputs = model(img_tensor)
        # 使用 Softmax 转化为百分比概率
        probabilities = torch.nn.functional.softmax(outputs, dim=1)[0]
        
        # 获取前 5 个最高概率及其索引
        top5_prob, top5_indices = torch.topk(probabilities, 5)
    
    return top5_prob, top5_indices

# ==========================================
# 4. 执行并打印诊断报告
# ==========================================
if __name__ == "__main__":
    MODEL_PATH = 'fruit_model.pth'
    IMG_PATH = r'E:\fruit project\test_apple.jpg'  # <--- 这里改成你想测的那张草莓图路径
    if not os.path.exists(IMG_PATH):
        print(f" ❌  找不到图片: {IMG_PATH}")
    else:
        net = load_model(MODEL_PATH)
        top5_p, top5_i = predict_top5(IMG_PATH, net)
        
        print("\n" + "="*30)
        print(" 🔍  AI 诊断报告 (Top-5)")
        print("="*30)
        
        for i in range(5):
            label = class_names[top5_i[i]]
            score = top5_p[i].item() * 100
            prefix = " 🎯  [第一名]" if i == 0 else f"   [候选 {i+1}]"
            print(f"{prefix} {label:20} | 置信度: {score:.2f}%")
        
        print("="*30)

        # 弹窗显示第一名的结果，方便截图
        best_label = class_names[top5_i[0]]
        best_score = top5_p[0].item() * 100
        
        plt.imshow(Image.open(IMG_PATH))
        plt.title(f"Best Match: {best_label} ({best_score:.2f}%)")
        plt.axis('off')
        plt.show()