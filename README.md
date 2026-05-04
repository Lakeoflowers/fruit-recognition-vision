# 果蔬识别 Vision

本项目是一个基于深度学习的果蔬识别系统，使用 PyTorch 和 MobileNetV2 实现 12 类果蔬图像分类，并整合了单张图片识别、DroidCam/摄像头实时识别和 Web 页面上传识别功能。

项目目标不是只完成模型训练，而是形成一个从数据准备、模型训练、模型保存、推理调用到前端交互展示的完整应用系统。

## 主要功能

- 12 类果蔬图像分类识别
- MobileNetV2 迁移学习训练
- 单张图片 Top-5 候选结果输出
- 摄像头实时画面识别与结果叠加显示
- 支持 DroidCam 手机摄像头输入
- Web 页面上传图片识别
- 上传图片自动保存到 `uploaded_images`
- Web 端展示类别、置信度、Top-5 排序和保存路径

## 识别类别

项目共支持 12 类果蔬：

```text
apple
banana
bayberry
blueberry
carrot
cherry
chilli pepper
eggplant
green beans
peanut
pear
strawberry
```

对应中文类别包括苹果、香蕉、杨梅、蓝莓、胡萝卜、樱桃、辣椒、茄子、豆角、花生、梨、草莓。

## 数据集说明

数据集采用 `torchvision.datasets.ImageFolder` 目录结构组织，文件夹名称即类别名称。

```text
data/
  train/
    apple/
    banana/
    ...
  val/
    apple/
    banana/
    ...
```

当前数据集规模：

- 训练集：12 类，每类 800 张，共 9600 张
- 验证集：12 类，每类 200 张，共 2400 张
- 总计：12000 张图片

## 技术路线

系统整体流程如下：

```text
图像数据
-> 数据预处理
-> MobileNetV2 迁移学习训练
-> 保存模型 fruit_model.pth
-> 单图识别 / 实时识别 / Web 上传识别
-> 输出类别与置信度
```

图像预处理主要包括：

- `Resize`：统一图像尺寸
- `RandomResizedCrop` / `CenterCrop`：裁剪为 224x224 输入尺寸
- `ToTensor`：转换为 PyTorch 张量
- `Normalize`：使用 ImageNet 均值和方差归一化

模型训练使用 MobileNetV2 作为基础网络，通过迁移学习修改最后的分类层，使模型输出 12 类果蔬结果。

## 项目结构

```text
fruit project/
  01_data_loader.py       数据集加载与图片预览
  02_train_model.py       MobileNetV2 模型训练脚本
  03_inference.py         单张图片识别脚本
  04_camera_demo.py       DroidCam/摄像头实时识别脚本
  05_web_ui.py            Web 后端入口与识别接口
  fruit_model.pth         训练完成后保存的模型权重
  data/                   训练集与验证集
  ui/
    index.html            Web 页面结构
    app.js                前端交互与接口请求
    styles.css            页面样式
  uploaded_images/        Web 上传图片保存目录
  tools/                  本地 ffmpeg 工具
```

## 运行方式

### 1. 启动 Web 识别系统

在项目根目录运行：

```bash
python 05_web_ui.py
```

启动后浏览器访问：

```text
http://127.0.0.1:8765
```

如果 8765 端口被占用，程序会自动尝试后续端口。

### 2. 单张图片识别

可以运行：

```bash
python 03_inference.py
```

脚本会加载 `fruit_model.pth`，对指定图片进行识别，并输出 Top-5 候选类别和置信度。

### 3. 摄像头实时识别

可以运行：

```bash
python 04_camera_demo.py
```

实时识别模块支持 DroidCam 手机摄像头输入，并会在视频画面中显示识别结果和置信度。

如需仅测试摄像头输入源：

```bash
python 04_camera_demo.py --test-camera
```

## Web 后端接口

`05_web_ui.py` 提供了三个主要接口：

- `GET /health`：检查后端是否正常运行
- `POST /predict-image`：接收前端上传图片，保存后调用模型识别
- `POST /launch-camera`：从 Web 页面启动实时摄像头识别脚本

前端页面会将图片转为 Base64 后发送给后端，后端完成模型推理，并以 JSON 格式返回识别结果。

## 测试结果

项目测试覆盖了以下内容：

- 数据集加载与类别统计
- 模型训练与权重保存
- 单张图片 Top-5 识别
- 摄像头实时识别
- Web 页面上传、保存路径和识别结果展示

测试样例中，茄子、香蕉、草莓、胡萝卜等图片均识别正确，置信度较高，说明模型在当前测试样本上具有较好的识别效果。

## 项目特点

- 使用轻量化 MobileNetV2，兼顾识别效果和推理速度
- 支持单图、实时摄像头、Web 上传三种识别方式
- Web 页面提供统一入口，便于展示和操作
- DroidCam 支持手机作为摄像头，降低硬件要求
- 模块划分清晰，便于后续维护和扩展

## 后续改进方向

- 扩充数据集规模，增加复杂背景和更多果蔬类别
- 保存训练过程中的准确率和损失曲线
- 优化实时识别帧率和低置信度判断逻辑
- 增加识别历史记录、批量图片识别和结果导出
- 后续可基于 Flask、Django 或 FastAPI 部署为在线 Web 应用
