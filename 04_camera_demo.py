import cv2
import ctypes
from ctypes import wintypes
import argparse
import os
from pathlib import Path
import subprocess
import time
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image, ImageDraw, ImageFont, ImageGrab
import numpy as np
from typing import Optional, Tuple, Union

# ==========================================
# 1. 基础配置与硬件检测
# ==========================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# DroidCam 输入优先级：
# 1. 本地 ffmpeg 读取 DroidCam Video 设备
# 2. DROIDCAM_URL 网络流
# 3. DroidCam Client 窗口截图兜底
DROIDCAM_WINDOW_TITLE = "DroidCam"
DROIDCAM_DEVICE_NAME = "DroidCam Video"
PROJECT_ROOT = Path(__file__).resolve().parent
LOCAL_FFMPEG = PROJECT_ROOT / "tools" / "ffmpeg-8.1-essentials_build" / "bin" / "ffmpeg.exe"

# 如果你以后有可直接访问的视频流，也可以填这个地址，例如：
# DROIDCAM_URL = "http://172.20.10.1:4747/video"
DROIDCAM_URL = os.environ.get("DROIDCAM_URL", "").strip()

# 中文映射字典
i18n_map = {
    'apple': '苹果', 'banana': '香蕉', 'bayberry': '杨梅', 'blueberry': '蓝莓',
    'carrot': '胡萝卜', 'cherry': '樱桃', 'chilli pepper': '辣椒', 'eggplant': '茄子',
    'green beans': '豆角', 'peanut': '花生', 'pear': '梨', 'strawberry': '草莓'
}

# 类别顺序（必须与你训练时的顺序一致）
class_names = ['apple', 'banana', 'bayberry', 'blueberry', 'carrot', 'cherry', 'chilli pepper', 'eggplant', 'green beans', 'peanut', 'pear', 'strawberry']

# ==========================================
# 2. 辅助功能：绘制中文 (解决 OpenCV 乱码问题)
# ==========================================
def draw_chinese_text(img, text, position, color=(0, 255, 0)):
    # OpenCV (BGR) 转 PIL (RGB)
    img_pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img_pil)
    
    # 尝试加载中文字体，天选3自带 SimHei (黑体)
    try:
        font = ImageFont.truetype("simhei.ttf", 40) 
    except:
        print("⚠️ 未找到黑体字库，使用默认字体")
        font = ImageFont.load_default()
    
    # 在图片上写字
    draw.text(position, text, font=font, fill=color)
    # PIL 转回 OpenCV
    return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

# ==========================================
# 3. 模型加载逻辑 (RTX 3060 专用)
# ==========================================
def load_model():
    # 使用 MobileNetV2 架构
    model = models.mobilenet_v2()
    num_ftrs = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(num_ftrs, len(class_names))
    
    # 加载你昨天辛苦训练好的 95% 准确率大脑
    model.load_state_dict(torch.load('fruit_model.pth', map_location=device))
    model = model.to(device) # 移至显卡加速
    model.eval() # 设置为预测模式
    return model


def create_capture(source: Union[int, str], backend: Optional[int]):
    if backend is None:
        return cv2.VideoCapture(source)
    return cv2.VideoCapture(source, backend)


class FFmpegDroidCamCapture:
    def __init__(self, device_name=DROIDCAM_DEVICE_NAME, width=1280, height=720, fps=30):
        if not LOCAL_FFMPEG.exists():
            raise RuntimeError(f"未找到本地 ffmpeg: {LOCAL_FFMPEG}")

        self.device_name = device_name
        self.width = width
        self.height = height
        self.frame_size = width * height * 3

        command = [
            str(LOCAL_FFMPEG),
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "dshow",
            "-rtbufsize",
            "256M",
            "-framerate",
            str(fps),
            "-video_size",
            f"{width}x{height}",
            "-i",
            f"video={device_name}",
            "-pix_fmt",
            "bgr24",
            "-f",
            "rawvideo",
            "-",
        ]

        self.process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )

    def read(self):
        if self.process.poll() is not None:
            return False, None

        raw_frame = self.process.stdout.read(self.frame_size)
        if len(raw_frame) != self.frame_size:
            return False, None

        frame = np.frombuffer(raw_frame, dtype=np.uint8).reshape((self.height, self.width, 3))
        return True, frame.copy()

    def release(self):
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.process.kill()


class DroidCamWindowCapture:
    def __init__(self, title_keyword=DROIDCAM_WINDOW_TITLE):
        self.title_keyword = title_keyword.lower()
        self.user32 = ctypes.windll.user32
        self.hwnd = self._find_window()

        if not self.hwnd:
            raise RuntimeError("没有找到 DroidCam Client 窗口，请先打开电脑端 DroidCam Client。")

        rect = self._get_window_rect()
        if rect is None:
            raise RuntimeError("无法读取 DroidCam Client 窗口位置。")

        self.rect = rect

    def _find_window(self):
        found = []

        @ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)
        def enum_handler(hwnd, _):
            if not self.user32.IsWindowVisible(hwnd):
                return True

            length = self.user32.GetWindowTextLengthW(hwnd)
            if length == 0:
                return True

            buffer = ctypes.create_unicode_buffer(length + 1)
            self.user32.GetWindowTextW(hwnd, buffer, length + 1)
            title = buffer.value

            if self.title_keyword in title.lower():
                found.append(hwnd)
                return False

            return True

        self.user32.EnumWindows(enum_handler, 0)
        return found[0] if found else None

    def _get_window_rect(self) -> Optional[Tuple[int, int, int, int]]:
        rect = wintypes.RECT()
        ok = self.user32.GetWindowRect(self.hwnd, ctypes.byref(rect))
        if not ok:
            return None

        left, top, right, bottom = rect.left, rect.top, rect.right, rect.bottom

        # 裁掉标题栏、菜单栏、底部控制区，只保留 DroidCam 主要视频画面。
        width = right - left
        height = bottom - top
        crop_left = left + int(width * 0.10)
        crop_top = top + int(height * 0.075)
        crop_right = left + int(width * 0.855)
        crop_bottom = top + int(height * 0.735)
        return crop_left, crop_top, crop_right, crop_bottom

    def read(self):
        img = ImageGrab.grab(bbox=self.rect)
        frame = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
        return True, frame

    def release(self):
        pass


def read_valid_frame(cap, attempts=20):
    for _ in range(attempts):
        ret, frame = cap.read()
        if ret and frame is not None and frame.size > 0:
            return frame
        time.sleep(0.05)
    return None


def open_capture_with_frame(source: Union[int, str], label: str, backend: Optional[int] = None):
    print(f"尝试 {label}: {source}")
    cap = create_capture(source, backend)

    if not cap.isOpened():
        cap.release()
        return None

    frame = read_valid_frame(cap)
    if frame is None:
        cap.release()
        return None

    height, width = frame.shape[:2]
    print(f"已连接视频源: {label} ({width}x{height})")
    return cap, label, (width, height)


def normalize_url_candidates(raw_source: str):
    value = raw_source.strip()
    if not value:
        return []

    # 允许直接输入 IP，例如 192.168.1.8，自动补成 DroidCam 视频流地址。
    if not value.startswith(("http://", "https://")):
        if ":" not in value:
            value = f"{value}:4747"
        value = f"http://{value}"

    base = value.rstrip("/")
    candidates = [base]

    # 如果用户只输入到端口，例如 http://192.168.1.8:4747，
    # 自动尝试 DroidCam 常见视频流路径。
    if base.count("/") <= 2:
        candidates = [
            base + "/video",
            base + "/mjpegfeed",
            base,
        ]

    # 去重并保持顺序。
    result = []
    for candidate in candidates:
        if candidate not in result:
            result.append(candidate)
    return result


def open_droidcam():
    print("正在连接 DroidCam 摄像头...")

    try:
        print(f"尝试 ffmpeg 读取设备: {DROIDCAM_DEVICE_NAME}")
        cap = FFmpegDroidCamCapture()
        ret, frame = cap.read()
        if ret and frame is not None:
            height, width = frame.shape[:2]
            print(f"已连接 DroidCam Video 设备 ({width}x{height})")
            return cap, "DroidCam Video via ffmpeg", (width, height)
        cap.release()
    except Exception as exc:
        print(f"ffmpeg 读取 DroidCam Video 失败: {exc}")

    if DROIDCAM_URL:
        for source in normalize_url_candidates(DROIDCAM_URL):
            result = open_capture_with_frame(source, "DroidCam URL")
            if result:
                return result

    # 这一步只有在 OpenCV 能通过 DirectShow 名称读取虚拟摄像头时才会成功。
    result = open_capture_with_frame(f"video={DROIDCAM_DEVICE_NAME}", "DroidCam virtual camera", cv2.CAP_DSHOW)
    if result:
        return result

    print("无法直接读取 DroidCam 虚拟摄像头，改为读取电脑端 DroidCam Client 窗口画面。")
    print("注意：窗口截图方式要求 DroidCam Client 窗口可见，最小化或被遮挡会影响画面。")
    cap = DroidCamWindowCapture()
    ret, frame = cap.read()
    if not ret or frame is None:
        raise RuntimeError("找到了 DroidCam Client 窗口，但无法读取窗口画面。")

    height, width = frame.shape[:2]
    print(f"已连接 DroidCam Client 窗口画面 ({width}x{height})")
    return cap, "DroidCam Client window", (width, height)


def test_camera_source():
    cap, selected_source, selected_resolution = open_droidcam()
    print(f"测试摄像头源: {selected_source}")
    print(f"测试分辨率: {selected_resolution[0]}x{selected_resolution[1]}")

    frame = None
    for _ in range(10):
        ret, frame = cap.read()
        if ret and frame is not None:
            break
        time.sleep(0.05)

    cap.release()

    if frame is None:
        raise RuntimeError("摄像头源已连接，但无法读取测试帧。")

    output_path = PROJECT_ROOT / "droidcam_test_frame.jpg"
    cv2.imwrite(str(output_path), frame)
    print(f"已保存测试帧: {output_path}")

# ==========================================
# 4. 实时推理循环
# ==========================================
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Fruit real-time recognition with DroidCam")
    parser.add_argument("--test-camera", action="store_true", help="只测试 DroidCam 输入源，不加载模型")
    args = parser.parse_args()

    if args.test_camera:
        test_camera_source()
        raise SystemExit(0)

    model = load_model()
    
    cap, selected_source, selected_resolution = open_droidcam()
    
    # 定义推理预处理变换
    preprocess = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    print("🟢 实时识别系统启动成功！")
    print(f"当前摄像头源: {selected_source}")
    print(f"当前分辨率: {selected_resolution[0]}x{selected_resolution[1]}")
    print("💡 提示：当置信度低于 90% 时将判定为未知物体。")

    while True:
        ret, frame = cap.read()
        if not ret: break

        # 图像处理准备
        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img_pil = Image.fromarray(img_rgb)
        input_tensor = preprocess(img_pil).unsqueeze(0).to(device)

        # 进行 AI 推理
        with torch.no_grad():
            outputs = model(input_tensor)
            probs = torch.nn.functional.softmax(outputs[0], dim=0)
            conf, preds = torch.max(probs, 0)
            
        confidence = conf.item() * 100
        
        # --- 核心改进：置信度过滤逻辑 ---
        # 如果置信度大于 90%，我们认为它认准了
        if confidence > 90:
            label_eng = class_names[preds.item()]
            label_chn = i18n_map.get(label_eng, label_eng)
            display_text = f"检测到：{label_chn} ({confidence:.1f}%)"
            text_color = (0, 255, 0) # 识别成功用绿色
        else:
            # 否则显示“非目标物体”
            display_text = "⚠️ 未发现目标果蔬..."
            text_color = (0, 165, 255) # 警告用橙色

        # 绘制交互界面
        frame = draw_chinese_text(frame, display_text, (20, 30), color=text_color)
        
        # 在天选3屏幕上显示
        cv2.imshow('Fruit AI - RTX 3060 Powered', frame)

        # 按 'q' 键退出预览
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
