from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import base64
import io
import json
import re
import subprocess
import sys
import time
import webbrowser


PROJECT_ROOT = Path(__file__).resolve().parent
UI_DIR = PROJECT_ROOT / "ui"
DATA_TRAIN_DIR = PROJECT_ROOT / "data" / "train"
MODEL_PATH = PROJECT_ROOT / "fruit_model.pth"
UPLOAD_DIR = PROJECT_ROOT / "uploaded_images"
HOST = "127.0.0.1"
PORT = 8765
PORT_SCAN_COUNT = 11
MAX_REQUEST_BYTES = 15 * 1024 * 1024

DISPLAY_NAMES = {
    "apple": "苹果",
    "banana": "香蕉",
    "bayberry": "杨梅",
    "blueberry": "蓝莓",
    "carrot": "胡萝卜",
    "cherry": "樱桃",
    "chilli pepper": "辣椒",
    "eggplant": "茄子",
    "green beans": "豆角",
    "peanut": "花生",
    "pear": "梨",
    "strawberry": "草莓",
}

_MODEL = None
_MODEL_CONTEXT = None


def read_class_names():
    if DATA_TRAIN_DIR.exists():
        names = sorted(item.name for item in DATA_TRAIN_DIR.iterdir() if item.is_dir())
        if names:
            return names
    return sorted(DISPLAY_NAMES)


def load_model_once():
    global _MODEL, _MODEL_CONTEXT

    if _MODEL is not None:
        return _MODEL, _MODEL_CONTEXT

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"找不到模型文件：{MODEL_PATH.name}")

    import torch
    import torch.nn as nn
    from torchvision import models, transforms

    class_names = read_class_names()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    try:
        model = models.mobilenet_v2(weights=None)
    except TypeError:
        model = models.mobilenet_v2(pretrained=False)

    model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(class_names))

    try:
        state_dict = torch.load(MODEL_PATH, map_location=device, weights_only=True)
    except TypeError:
        state_dict = torch.load(MODEL_PATH, map_location=device)

    model.load_state_dict(state_dict)
    model = model.to(device)
    model.eval()

    transform = transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )

    _MODEL = model
    _MODEL_CONTEXT = {
        "torch": torch,
        "transforms": transforms,
        "device": device,
        "class_names": class_names,
        "transform": transform,
    }
    return _MODEL, _MODEL_CONTEXT


def predict_image(image_bytes):
    from PIL import Image

    model, context = load_model_once()
    torch = context["torch"]
    device = context["device"]
    class_names = context["class_names"]
    transform = context["transform"]

    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    image_tensor = transform(image).unsqueeze(0).to(device)

    start_time = time.perf_counter()
    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = torch.nn.functional.softmax(outputs, dim=1)[0]
        top_count = min(5, len(class_names))
        top_probabilities, top_indices = torch.topk(probabilities, top_count)
    elapsed_ms = round((time.perf_counter() - start_time) * 1000, 1)

    predictions = []
    for probability, index in zip(top_probabilities, top_indices):
        class_name = class_names[index.item()]
        score = float(probability.item())
        predictions.append(
            {
                "class_name": class_name,
                "display_name": DISPLAY_NAMES.get(class_name, class_name),
                "score": score,
                "score_percent": round(score * 100, 2),
            }
        )

    return {
        "best": predictions[0],
        "predictions": predictions,
        "elapsed_ms": elapsed_ms,
        "device": str(device).upper(),
        "class_count": len(class_names),
    }


def safe_upload_name(filename):
    name = Path(filename or "uploaded-image.jpg").name
    stem = Path(name).stem.strip() or "uploaded-image"
    suffix = Path(name).suffix.lower() or ".jpg"
    stem = re.sub(r"[^\w\u4e00-\u9fff.-]+", "_", stem, flags=re.UNICODE).strip("._")
    if not stem:
        stem = "uploaded-image"
    return f"{stem}{suffix}"


def save_uploaded_image(filename, image_bytes):
    UPLOAD_DIR.mkdir(exist_ok=True)
    target = UPLOAD_DIR / safe_upload_name(filename)

    if target.exists():
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        target = target.with_name(f"{target.stem}_{timestamp}{target.suffix}")

    target.write_bytes(image_bytes)
    return target


class UIRequestHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(UI_DIR), **kwargs)

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        super().end_headers()

    def do_GET(self):
        if self.path == "/health":
            self._send_json(
                {
                    "ok": True,
                    "app": "fruit-project-web-ui",
                    "project_root": str(PROJECT_ROOT),
                    "model_exists": MODEL_PATH.exists(),
                }
            )
            return

        if self.path in ("/", ""):
            self.path = "/index.html"
        return super().do_GET()

    def do_OPTIONS(self):
        self.send_response(204)
        self.end_headers()

    def do_POST(self):
        if self.path == "/launch-camera":
            self._launch_camera_demo()
            return

        if self.path == "/predict-image":
            self._predict_uploaded_image()
            return

        self._send_json(
            {
                "message": (
                    f"接口不存在：{self.path}。请确认已经停止旧服务，并重新运行 python 05_web_ui.py 后访问 "
                    f"http://{HOST}:{PORT}"
                )
            },
            status_code=404,
        )

    def _launch_camera_demo(self):
        script_path = PROJECT_ROOT / "04_camera_demo.py"

        if not script_path.exists():
            self._send_json({"message": f"未找到程序文件：{script_path.name}"}, status_code=404)
            return

        try:
            subprocess.Popen([sys.executable, str(script_path)], cwd=str(PROJECT_ROOT))
        except Exception as exc:
            self._send_json({"message": f"启动失败：{exc}"}, status_code=500)
            return

        self._send_json({"message": "实时摄像头识别已启动，请查看弹出的识别窗口。"})

    def _predict_uploaded_image(self):
        try:
            content_length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._send_json({"message": "请求长度无效。"}, status_code=400)
            return

        if content_length <= 0:
            self._send_json({"message": "没有收到图片数据。"}, status_code=400)
            return

        if content_length > MAX_REQUEST_BYTES:
            self._send_json({"message": "图片过大，请选择 10MB 以内的图片。"}, status_code=413)
            return

        try:
            payload = json.loads(self.rfile.read(content_length).decode("utf-8"))
            image_data = payload.get("image", "")
            filename = payload.get("filename", "uploaded-image")

            if "," in image_data:
                image_data = image_data.split(",", 1)[1]

            image_bytes = base64.b64decode(image_data, validate=True)
            image_path = save_uploaded_image(filename, image_bytes)
            result = predict_image(image_path.read_bytes())
        except Exception as exc:
            self._send_json({"message": f"识别失败：{exc}"}, status_code=500)
            return

        self._send_json(
            {
                "message": "识别完成",
                "filename": filename,
                "image_path": str(image_path),
                **result,
            }
        )

    def _send_json(self, payload, status_code=200):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def main():
    if not UI_DIR.exists():
        raise FileNotFoundError(f"UI directory not found: {UI_DIR}")

    server = None
    selected_port = None

    for port in range(PORT, PORT + PORT_SCAN_COUNT):
        try:
            server = ThreadingHTTPServer((HOST, port), UIRequestHandler)
            selected_port = port
            break
        except OSError:
            continue

    if server is None or selected_port is None:
        raise RuntimeError(f"无法启动 Web UI，端口 {PORT}-{PORT + PORT_SCAN_COUNT - 1} 都不可用。")

    url = f"http://{HOST}:{selected_port}"

    print("=" * 46)
    print("果蔬识别Vision Web UI 已启动")
    print(f"浏览器地址：{url}")
    print(f"后端自检：{url}/health")
    print("按 Ctrl+C 停止服务")
    print("=" * 46)

    if "--no-browser" not in sys.argv:
        try:
            webbrowser.open(url)
        except Exception:
            print("浏览器无法自动打开，请手动访问上面的地址。")

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nWeb UI 已停止。")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
