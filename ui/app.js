const previewTrigger = document.getElementById("previewTrigger");
const launchSystem = document.getElementById("launchSystem");
const launchStatus = document.getElementById("launchStatus");
const experiencePanel = document.getElementById("experiencePanel");
const closeExperience = document.getElementById("closeExperience");
const chooseUpload = document.getElementById("chooseUpload");
const chooseRealtime = document.getElementById("chooseRealtime");
const uploadPanel = document.getElementById("uploadPanel");
const imageInput = document.getElementById("imageInput");
const dropZone = document.getElementById("dropZone");
const previewBox = document.getElementById("previewBox");
const imagePreview = document.getElementById("imagePreview");
const fileName = document.getElementById("fileName");
const fileMeta = document.getElementById("fileMeta");
const predictButton = document.getElementById("predictButton");
const resultContent = document.getElementById("resultContent");
const bestLabel = document.getElementById("bestLabel");
const bestScore = document.getElementById("bestScore");
const elapsedTime = document.getElementById("elapsedTime");
const deviceName = document.getElementById("deviceName");
const savedPath = document.getElementById("savedPath");
const predictionList = document.getElementById("predictionList");
const hiddenSections = document.querySelectorAll(".feature-strip, .workflow, .tech-showcase");
const backendPorts = [
  ...Array.from({ length: 11 }, (_, index) => 8765 + index),
  ...Array.from({ length: 11 }, (_, index) => 8000 + index),
];
let cachedApiBase = null;

let selectedFile = null;
let selectedDataUrl = "";

function setStatus(message) {
  if (launchStatus) {
    launchStatus.textContent = message;
  }
}

function formatBytes(bytes) {
  if (!bytes) return "0 KB";
  const units = ["B", "KB", "MB", "GB"];
  const index = Math.min(Math.floor(Math.log(bytes) / Math.log(1024)), units.length - 1);
  return `${(bytes / 1024 ** index).toFixed(index === 0 ? 0 : 1)} ${units[index]}`;
}

function animateVisibleCards() {
  document.querySelectorAll(".feature-card, .workflow-card, .tech-card").forEach((node, index) => {
    node.classList.remove("reveal");
    window.setTimeout(() => node.classList.add("reveal"), index * 70);
  });
}

function currentOriginLooksLikeBackend() {
  return (
    /^127\.0\.0\.1:8\d\d\d$/.test(window.location.host) ||
    /^localhost:8\d\d\d$/.test(window.location.host)
  );
}

async function probeBackend(baseUrl) {
  const response = await fetch(`${baseUrl}/health`, {
    cache: "no-store",
  });

  if (!response.ok) {
    return false;
  }

  const result = await response.json();
  return result && result.app === "fruit-project-web-ui";
}

async function resolveApiBase() {
  if (cachedApiBase !== null) {
    return cachedApiBase;
  }

  if (currentOriginLooksLikeBackend()) {
    try {
      if (await probeBackend("")) {
        cachedApiBase = "";
        return cachedApiBase;
      }
    } catch (error) {
      // Continue scanning explicit localhost ports.
    }
  }

  for (const port of backendPorts) {
    const baseUrl = `http://127.0.0.1:${port}`;
    try {
      if (await probeBackend(baseUrl)) {
        cachedApiBase = baseUrl;
        return cachedApiBase;
      }
    } catch (error) {
      // Try the next port.
    }
  }

  throw new Error(
    "无法连接 05 后端。请先运行 python 05_web_ui.py，并使用终端显示的浏览器地址打开页面，通常是 http://127.0.0.1:8765。"
  );
}

async function requestJson(path, options) {
  let response;

  try {
    const apiBase = await resolveApiBase();
    response = await fetch(`${apiBase}${path}`, options);
  } catch (error) {
    throw new Error(error.message || "无法连接 05 后端。");
  }

  const text = await response.text();
  let result;

  try {
    result = text ? JSON.parse(text) : {};
  } catch (error) {
    if (text.trim().startsWith("<")) {
      throw new Error(
        "接口返回了网页内容，不是识别结果。通常是旧的 05 服务未重启，或直接打开了 ui/index.html。请关闭旧窗口后重新运行 python 05_web_ui.py。"
      );
    }

    throw new Error("接口返回内容不是有效 JSON，请重启 05_web_ui.py 后再试。");
  }

  if (!response.ok) {
    throw new Error(result.message || `请求失败：${response.status}`);
  }

  return result;
}

async function launchRealtimeRecognition() {
  setStatus("正在启动实时摄像头识别，请稍等...");

  try {
    const result = await requestJson("/launch-camera", { method: "POST" });
    setStatus(result.message || "实时识别程序已启动。");
  } catch (error) {
    setStatus(`启动失败：${error.message}`);
  }
}

function handleFile(file) {
  if (!file) return;

  if (!file.type.startsWith("image/")) {
    setStatus("请选择图片文件。");
    return;
  }

  selectedFile = file;
  const reader = new FileReader();

  reader.onload = () => {
    selectedDataUrl = reader.result;
    imagePreview.src = selectedDataUrl;
    previewBox.classList.add("has-image");
    fileName.textContent = file.name;
    fileMeta.textContent = `${formatBytes(file.size)} · ${file.type || "image"}`;
    predictButton.disabled = false;
    setStatus(`已选择图片：${file.name}`);
  };

  reader.readAsDataURL(file);
}

function renderPredictions(result) {
  resultContent.classList.remove("is-hidden");
  bestLabel.textContent = result.best.display_name;
  bestScore.textContent = `${result.best.score_percent.toFixed(2)}%`;
  elapsedTime.textContent = `耗时 ${result.elapsed_ms} ms`;
  deviceName.textContent = `设备 ${result.device}`;
  savedPath.textContent = result.image_path ? `已保存路径：${result.image_path}` : "";

  predictionList.innerHTML = "";
  result.predictions.forEach((item, index) => {
    const row = document.createElement("div");
    row.className = "prediction-row";
    row.innerHTML = `
      <span>${index + 1}</span>
      <strong>${item.display_name}<small>${item.class_name}</small></strong>
      <div><i style="width: ${Math.max(item.score_percent, 3)}%"></i></div>
      <em>${item.score_percent.toFixed(2)}%</em>
    `;
    predictionList.appendChild(row);
  });
}

if (previewTrigger) {
  previewTrigger.addEventListener("click", () => {
    const shouldExpand = Array.from(hiddenSections).some((section) => section.classList.contains("is-hidden"));

    hiddenSections.forEach((section) => {
      section.classList.toggle("is-hidden", !shouldExpand);
    });

    previewTrigger.textContent = shouldExpand ? "收起设计亮点" : "查看设计亮点";
    previewTrigger.setAttribute("aria-expanded", String(shouldExpand));

    if (shouldExpand) {
      animateVisibleCards();
    }
  });
}

if (launchSystem && experiencePanel) {
  launchSystem.addEventListener("click", () => {
    experiencePanel.classList.remove("is-hidden");
    setStatus("请选择图片上传识别或实时摄像头识别。");
  });
}

resolveApiBase()
  .then((baseUrl) => {
    if (baseUrl) {
      setStatus(`已连接 05 后端：${baseUrl}。请选择体验方式。`);
    }
  })
  .catch(() => {
    setStatus("请先运行 python 05_web_ui.py，再进行图片识别或实时识别。");
  });

if (closeExperience && experiencePanel) {
  closeExperience.addEventListener("click", () => {
    experiencePanel.classList.add("is-hidden");
    setStatus("体验选择已收起，需要时可再次点击开始体验系统。");
  });
}

if (chooseUpload && uploadPanel) {
  chooseUpload.addEventListener("click", () => {
    uploadPanel.classList.remove("is-hidden");
    setStatus("请选择图片，系统会自动保存路径并完成识别。");
  });
}

if (chooseRealtime) {
  chooseRealtime.addEventListener("click", () => {
    launchRealtimeRecognition();
  });
}

if (imageInput) {
  imageInput.addEventListener("change", (event) => {
    handleFile(event.target.files[0]);
  });
}

if (dropZone) {
  ["dragenter", "dragover"].forEach((eventName) => {
    dropZone.addEventListener(eventName, (event) => {
      event.preventDefault();
      dropZone.classList.add("is-dragging");
    });
  });

  ["dragleave", "drop"].forEach((eventName) => {
    dropZone.addEventListener(eventName, (event) => {
      event.preventDefault();
      dropZone.classList.remove("is-dragging");
    });
  });

  dropZone.addEventListener("drop", (event) => {
    handleFile(event.dataTransfer.files[0]);
  });
}

if (predictButton) {
  predictButton.addEventListener("click", async () => {
    if (!selectedFile || !selectedDataUrl) return;

    predictButton.disabled = true;
    predictButton.textContent = "识别中...";
    setStatus("正在调用单图识别功能，请稍等。");

    try {
      const result = await requestJson("/predict-image", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          filename: selectedFile.name,
          image: selectedDataUrl,
        }),
      });

      renderPredictions(result);
      setStatus(`识别完成：${result.best.display_name}，置信度 ${result.best.score_percent.toFixed(2)}%。`);
    } catch (error) {
      setStatus(`识别失败：${error.message}`);
    } finally {
      predictButton.disabled = false;
      predictButton.textContent = "开始图片识别";
    }
  });
}
