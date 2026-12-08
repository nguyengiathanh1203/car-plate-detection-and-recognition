"use strict";

const $ = (id) => document.getElementById(id);
const state = {
  kind: "image",
  file: null,
  preview: null,
  result: null,
  selected: null,
  busy: false,
  generation: 0,
  jobId: null,
  upload: null,
  request: null,
  maxBytes: 200 * 1024 * 1024,
  maxVideoSeconds: 600,
};
const extensions = {
  image: ["jpg", "jpeg", "png", "webp", "bmp"],
  video: ["mp4", "mov", "avi", "mkv", "webm"],
};
const delay = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const node = (tag, className, text) => {
  const element = document.createElement(tag);
  if (className) element.className = className;
  if (text !== undefined) element.textContent = text;
  return element;
};
const time = (seconds) => {
  const value = Math.max(0, Math.floor(seconds || 0));
  const hours = Math.floor(value / 3600);
  return (
    (hours ? `${hours}:` : "") +
    `${String(Math.floor(value / 60) % 60).padStart(2, "0")}:${String(value % 60).padStart(2, "0")}`
  );
};
const size = (bytes) =>
  bytes < 1024 * 1024
    ? `${Math.ceil(bytes / 1024)} KB`
    : `${(bytes / 1024 / 1024).toFixed(1)} MB`;
const intervalLabel = (interval) =>
  `${time(interval.start)} – ${time(interval.end)}`;
const validConfidence = (value) =>
  typeof value === "number" &&
  Number.isFinite(value) &&
  value >= 0 &&
  value <= 1;
const confidenceText = (value) =>
  validConfidence(value)
    ? `${(value * 100).toLocaleString("vi-VN", { minimumFractionDigits: 1, maximumFractionDigits: 1 })}%`
    : "—";

function notify(message = "", type = "") {
  $("notice").textContent = message;
  $("notice").className = `notice ${type}`;
  $("notice").hidden = !message;
}

function badge(text, type = "") {
  $("result-status").textContent = text;
  $("result-status").className = `status-badge ${type}`;
}

function setBusy(busy) {
  state.busy = busy;
  for (const id of [
    "choose-file",
    "drop-zone",
    "clear-file",
    "image-tab",
    "video-tab",
  ])
    $(id).disabled = busy;
  $("recognize").disabled = busy || !state.file;
  $("recognize").hidden = busy;
  $("cancel").hidden = !busy;
  $("processing").hidden = !busy;
}

function progress(value, message) {
  const amount = Math.min(100, Math.max(0, Math.round(value)));
  $("progress").value = amount;
  $("progress").textContent = `${amount}%`;
  $("progress-value").textContent = `${amount}%`;
  $("progress-label").textContent = message;
}

function releaseMedia() {
  $("result-video").pause();
  $("result-video").removeAttribute("src");
  $("result-video").load();
  $("result-image").removeAttribute("src");
  if (state.preview) URL.revokeObjectURL(state.preview);
  state.preview = null;
}

function resetResults() {
  state.result = null;
  state.selected = null;
  $("plate-rows").replaceChildren();
  $("image-boxes").replaceChildren();
  $("plate-count").textContent = "0 biển số";
  for (const id of [
    "selected-plate",
    "table-scroll",
    "list-footer",
    "download-media",
  ])
    $(id).hidden = true;
  $("empty-list").hidden = false;
  $("empty-list").querySelector("h3").textContent = "Chưa có kết quả nhận diện";
  $("empty-list").querySelector("p").textContent =
    "Kết quả gồm ảnh cắt và các ký tự được sắp xếp theo đúng thứ tự.";
  $("media-description").textContent = "Hỗ trợ biển số một hàng và hai hàng";
}

function setKind(kind) {
  if (state.busy || state.kind === kind) return;
  clearFile();
  state.kind = kind;
  for (const tab of document.querySelectorAll(".tab")) {
    const active = tab.dataset.kind === kind;
    tab.classList.toggle("active", active);
    tab.setAttribute("aria-selected", String(active));
    tab.tabIndex = active ? 0 : -1;
  }
  const isVideo = kind === "video";
  $("upload-panel").setAttribute("aria-labelledby", `${kind}-tab`);
  $("file-input").accept = isVideo
    ? ".mp4,.mov,.avi,.mkv,.webm"
    : "image/jpeg,image/png,image/webp,image/bmp";
  $("file-hint").textContent =
    `${isVideo ? "MP4, MOV, AVI, MKV, WEBM" : "JPG, PNG, WEBP, BMP"} · tối đa ${Math.round(state.maxBytes / 1024 / 1024)} MB`;
  $("drop-title").replaceChildren(
    document.createTextNode(`Kéo thả ${isVideo ? "video" : "ảnh"} hoặc `),
    node("span", "blue-text", "chọn tệp"),
  );
  $("drop-hint").textContent = isVideo
    ? `Video tối đa ${Math.round(state.maxVideoSeconds / 60)} phút · khuyên dùng MP4`
    : "Chọn ảnh có một hoặc nhiều biển số";
  $("media-title").textContent = isVideo ? "Video kết quả" : "Hình ảnh kết quả";
  $("empty-media").querySelector("h3").textContent =
    `${isVideo ? "Video" : "Hình ảnh"} của bạn sẽ xuất hiện tại đây`;
  $("list-description").textContent = isVideo
    ? "Gộp cùng biển số và lưu các khoảng thời gian xuất hiện."
    : "Mỗi vùng biển số là một kết quả riêng.";
  $("time-heading").hidden = !isVideo;
  $("table-help").textContent = isVideo
    ? "Chọn một dòng để xem lại đoạn video tương ứng."
    : "Chọn một dòng để làm nổi bật biển số trong ảnh.";
}

function clearFile() {
  if (state.busy) return;
  state.generation++;
  state.file = null;
  releaseMedia();
  resetResults();
  notify();
  $("file-input").value = "";
  $("file-name").textContent = "Chưa chọn tệp";
  $("file-meta").textContent = "Tệp của bạn sẽ hiển thị ở đây";
  $("clear-file").hidden = true;
  $("empty-media").hidden = false;
  $("image-view").hidden = true;
  $("result-video").hidden = true;
  badge("Chờ chọn tệp");
  setBusy(false);
}

function chooseFile(file) {
  if (!file || state.busy) return;
  const extension = file.name.split(".").pop().toLowerCase();
  const kind = Object.keys(extensions).find((key) =>
    extensions[key].includes(extension),
  );
  if (!kind)
    return notify(
      "Định dạng không được hỗ trợ. Hãy chọn ảnh JPG/PNG/WEBP/BMP hoặc video MP4/MOV/AVI/MKV/WEBM.",
      "error",
    );
  if (file.size === 0)
    return notify("Tệp đang trống. Vui lòng chọn tệp khác.", "error");
  if (file.size > state.maxBytes)
    return notify(
      `Tệp quá lớn. Giới hạn hiện tại là ${size(state.maxBytes)}.`,
      "error",
    );
  if (kind !== state.kind) setKind(kind);
  clearFile();
  state.file = file;
  state.preview = URL.createObjectURL(file);
  $("file-name").textContent = file.name;
  $("file-meta").textContent = size(file.size);
  $("clear-file").hidden = false;
  $("empty-media").hidden = true;
  if (kind === "image") {
    $("image-view").hidden = false;
    $("result-image").src = state.preview;
    $("result-image").alt = "Ảnh đầu vào, chưa nhận diện";
  } else {
    $("result-video").hidden = false;
    $("result-video").src = state.preview;
  }
  badge("Chưa xử lý");
  setBusy(false);
  $("media-description").textContent =
    "Tệp đầu vào · bấm Bắt đầu nhận diện để xử lý";
}

function uploadFile(file, generation) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    state.upload = xhr;
    xhr.open("POST", "/api/jobs");
    xhr.timeout = 180000;
    xhr.upload.onprogress = (event) => {
      if (generation === state.generation && event.lengthComputable)
        progress((event.loaded / event.total) * 10, "Đang tải tệp lên…");
    };
    xhr.onload = () => {
      state.upload = null;
      let data;
      try {
        data = JSON.parse(xhr.responseText);
      } catch {
        return reject(new Error("Máy chủ trả về dữ liệu không hợp lệ."));
      }
      if (xhr.status >= 200 && xhr.status < 300) resolve(data);
      else
        reject(
          new Error(
            typeof data.detail === "string"
              ? data.detail
              : "Không tải được tệp lên.",
          ),
        );
    };
    xhr.onerror = () =>
      reject(
        new Error("Không kết nối được máy chủ. Hãy chạy FastAPI rồi thử lại."),
      );
    xhr.ontimeout = () =>
      reject(
        new Error(
          "Tải tệp quá lâu. Hãy kiểm tra kết nối hoặc chọn tệp nhỏ hơn.",
        ),
      );
    xhr.onabort = () => reject(new DOMException("Đã hủy", "AbortError"));
    const data = new FormData();
    data.append("file", file);
    data.append("kind", state.kind);
    xhr.send(data);
  });
}

async function recognize() {
  if (!state.file || state.busy) return;
  const generation = ++state.generation;
  state.jobId = null;
  resetResults();
  notify();
  setBusy(true);
  badge("Đang xử lý", "busy");
  progress(0, "Đang tải tệp lên…");
  try {
    const created = await uploadFile(state.file, generation);
    if (generation !== state.generation) {
      fetch(`/api/jobs/${created.id}`, { method: "DELETE" }).catch(() => {});
      return;
    }
    state.jobId = created.id;
    while (generation === state.generation) {
      state.request = new AbortController();
      const timeout = setTimeout(() => state.request?.abort(), 20000);
      let response;
      try {
        response = await fetch(`/api/jobs/${state.jobId}`, {
          signal: state.request.signal,
        });
      } finally {
        clearTimeout(timeout);
      }
      if (!response.ok)
        throw new Error("Không đọc được tiến độ xử lý. Hãy thử lại.");
      const job = await response.json();
      if (generation !== state.generation) return;
      progress(10 + job.progress * 0.9, job.message);
      if (job.status === "failed")
        throw new Error(job.error || "Xử lý thất bại.");
      if (job.status === "cancelled") throw new Error("Tác vụ đã được hủy.");
      if (job.status === "completed") {
        appendPredictionLog(job.result);
        renderResult(job.result);
        badge("Đã xử lý", "success");
        return;
      }
      await delay(700);
    }
  } catch (error) {
    if (generation === state.generation) {
      notify(
        error.name === "AbortError"
          ? "Kết nối bị gián đoạn. Hãy thử lại."
          : error.message,
        "error",
      );
      badge("Chưa hoàn tất");
    }
  } finally {
    if (generation === state.generation) {
      state.upload = null;
      state.request = null;
      setBusy(false);
    }
  }
}

async function cancel() {
  const id = state.jobId;
  ++state.generation;
  state.upload?.abort();
  state.request?.abort();
  state.upload = null;
  state.request = null;
  setBusy(false);
  badge("Đã hủy");
  notify("Đã hủy xử lý. Bạn có thể chọn tệp khác hoặc thử lại.");
  if (id) {
    try {
      const response = await fetch(`/api/jobs/${id}`, { method: "DELETE" });
      if (!response.ok)
        notify(
          "Đã dừng chờ kết quả, nhưng chưa xác nhận hủy trên máy chủ.",
          "warning",
        );
    } catch {
      notify(
        "Đã dừng chờ kết quả; máy chủ chưa xác nhận hủy tác vụ.",
        "warning",
      );
    }
  }
}

function appendPredictionLog(result) {
  if (!result.prediction_log) return;
  const list = $("prediction-log-list");
  for (const previous of list.children) previous.open = false;
  const entry = node("details", "prediction-log-entry");
  entry.open = true;
  const summary = node("summary");
  summary.append(
    node("span", "prediction-log-file", state.file.name),
    node(
      "span",
      "muted",
      `${new Date().toLocaleTimeString("vi-VN")} · ${result.prediction_log.status} · ${result.prediction_log.processing_time_ms.total} ms`,
    ),
  );
  const download = node("a", "text-link", "Tải log JSON");
  download.href = result.prediction_log_url;
  download.download = "prediction.json";
  entry.append(
    summary,
    node("pre", "prediction-log-json", JSON.stringify(result.prediction_log, null, 2)),
    download,
  );
  list.prepend(entry);
  while (list.children.length > 30) list.lastElementChild.remove();
  $("prediction-log-empty").hidden = true;
  $("prediction-log-count").textContent = `${list.children.length} lần`;
}

function renderResult(result) {
  state.result = result;
  const isVideo = result.kind === "video";
  $("empty-media").hidden = true;
  $("image-view").hidden = isVideo;
  $("result-video").hidden = !isVideo;
  if (isVideo) {
    $("result-video").src = result.media_url;
    $("result-video").load();
  } else {
    $("result-image").src = result.media_url;
    $("result-image").alt = "Ảnh kết quả với các vùng biển số có thể chọn";
  }
  $("download-media").href = result.download_url;
  $("download-media").hidden = false;
  $("download-media").download = isVideo
    ? "video-ket-qua.mp4"
    : "anh-ket-qua.jpg";
  $("media-description").textContent = isVideo
    ? `Video kết quả · ${result.sample_fps.toFixed(1)} khung hình/giây · không có âm thanh`
    : `${result.width} × ${result.height} px · chọn khung để xem chi tiết`;
  $("plate-count").textContent = `${result.plates.length} biển số`;
  $("empty-list").hidden = result.plates.length > 0;
  $("table-scroll").hidden = !result.plates.length;
  $("list-footer").hidden = !result.plates.length;
  if (!result.plates.length) {
    $("empty-list").querySelector("h3").textContent = "Không tìm thấy biển số";
    $("empty-list").querySelector("p").textContent =
      "Hãy thử ảnh rõ hơn hoặc video có biển số đủ lớn, ít nhòe.";
  }
  for (const plate of result.plates) {
    const row = node("tr");
    row.dataset.id = plate.id;
    row.append(node("td", "", String(plate.id)));
    row.append(
      node(
        "td",
        plate.text ? "plate-value" : "plate-value unreadable",
        plate.text || "Chưa đọc được",
      ),
    );
    const cropCell = node("td");
    const crop = node("img");
    crop.src = plate.crop_url;
    crop.alt = `Ảnh cắt biển số ${plate.id}`;
    crop.loading = "lazy";
    cropCell.append(crop);
    row.append(cropCell);
    const confidenceCell = node(
      "td",
      "confidence-value",
      confidenceText(plate.confidence),
    );
    confidenceCell.title =
      "Điểm tổng hợp model, chưa hiệu chuẩn thành xác suất biển số đúng.";
    row.append(confidenceCell);
    if (isVideo)
      row.append(
        node(
          "td",
          "time-value",
          (plate.intervals || []).map(intervalLabel).join("\n"),
        ),
      );
    const action = node("td");
    const view = node("button", "view-button", "Xem");
    view.setAttribute(
      "aria-label",
      `Xem biển số ${plate.id}: ${plate.text || "chưa đọc được"}`,
    );
    action.append(view);
    row.append(action);
    row.addEventListener("click", () => selectPlate(plate.id, true));
    $("plate-rows").append(row);
    if (!isVideo) {
      const [x1, y1, x2, y2] = plate.bbox;
      const box = node("button", "detection-box");
      box.dataset.id = plate.id;
      Object.assign(box.style, {
        left: `${(x1 / result.width) * 100}%`,
        top: `${(y1 / result.height) * 100}%`,
        width: `${((x2 - x1) / result.width) * 100}%`,
        height: `${((y2 - y1) / result.height) * 100}%`,
      });
      box.setAttribute("aria-label", `Chọn biển số ${plate.id}`);
      if (x1 + x2 > result.width) box.classList.add("label-right");
      if (Array.isArray(plate.polygon) && plate.polygon.length === 4) {
        const outline = document.createElementNS(
          "http://www.w3.org/2000/svg",
          "svg",
        );
        const polygon = document.createElementNS(
          "http://www.w3.org/2000/svg",
          "polygon",
        );
        outline.classList.add("detection-outline");
        outline.setAttribute("viewBox", `0 0 ${x2 - x1} ${y2 - y1}`);
        outline.setAttribute("preserveAspectRatio", "none");
        outline.setAttribute("aria-hidden", "true");
        polygon.setAttribute(
          "points",
          plate.polygon.map(([x, y]) => `${x - x1},${y - y1}`).join(" "),
        );
        outline.append(polygon);
        box.append(outline);
        box.classList.add("has-polygon");
      }
      box.append(
        node(
          "span",
          "",
          `${plate.id}. ${plate.text || "Chưa đọc được"} · ${confidenceText(plate.confidence)}`,
        ),
      );
      box.addEventListener("click", () => selectPlate(plate.id));
      $("image-boxes").append(box);
    }
  }
  if (result.plates.length) selectPlate(result.plates[0].id);
  notify((result.warnings || []).join("\n"), "warning");
}

function seek(seconds) {
  const video = $("result-video");
  const move = () => {
    video.currentTime = Math.max(0, seconds);
  };
  if (video.readyState >= 1) move();
  else video.addEventListener("loadedmetadata", move, { once: true });
}

function selectPlate(id, shouldSeek = false) {
  const plate = state.result?.plates.find((entry) => entry.id === id);
  if (!plate) return;
  state.selected = plate;
  $("selected-plate").hidden = false;
  $("selected-index").textContent = `#${plate.id}`;
  $("selected-crop").src = plate.crop_url;
  $("selected-text").textContent = plate.text || "Chưa đọc được ký tự";
  $("selected-confidence").textContent =
    `Độ tin cậy: ${confidenceText(plate.confidence)}`;
  $("selected-confidence").title =
    "Confidence phát hiện biển số × trung bình confidence phân loại ký tự; chưa hiệu chuẩn xác suất.";
  $("copy-result").disabled = !plate.text;
  $("selected-lines").textContent =
    plate.lines.length > 1
      ? `Hàng trên: ${plate.lines[0]}\nHàng dưới: ${plate.lines[1]}`
      : plate.lines.length === 1
        ? "Biển số một hàng"
        : "Chưa xác định được hàng ký tự";
  $("character-chips").replaceChildren(
    ...plate.characters.map((character) => {
      const chip = node("span", "character-chip");
      chip.append(
        node("span", "character-label", character.label),
        node(
          "small",
          "character-confidence",
          confidenceText(character.confidence),
        ),
      );
      chip.title = `Ký tự ${character.label}: ${confidenceText(character.confidence)}`;
      return chip;
    }),
  );
  $("selected-intervals").replaceChildren();
  for (const interval of plate.intervals || []) {
    const button = node("button", "interval-button", intervalLabel(interval));
    button.title = "Tua đến lần xuất hiện này";
    button.addEventListener("click", () => seek(interval.start));
    $("selected-intervals").append(button);
  }
  for (const item of document.querySelectorAll("tr[data-id], .detection-box"))
    item.classList.toggle("selected", Number(item.dataset.id) === id);
  if (shouldSeek && state.result.kind === "video" && plate.intervals.length)
    seek(plate.intervals[0].start);
}

async function copyResult() {
  if (!state.selected?.text) return;
  try {
    await navigator.clipboard.writeText(state.selected.text);
    const label = $("copy-result").lastChild;
    label.nodeValue = "Đã sao chép";
    setTimeout(() => {
      label.nodeValue = "Sao chép kết quả";
    }, 1800);
  } catch {
    notify(
      "Chưa sao chép được. Bạn có thể bôi đen chuỗi biển số để sao chép thủ công.",
      "warning",
    );
  }
}

function exportCsv() {
  if (!state.result) return;
  const cell = (value) => `"${String(value).replace(/"/g, '""')}"`;
  const rows = [
    [
      "STT",
      "Biển số",
      "Độ tin cậy (%)",
      "Hàng ký tự",
      "Các khoảng xuất hiện (giây)",
    ],
  ];
  for (const plate of state.result.plates)
    rows.push([
      plate.id,
      plate.text,
      validConfidence(plate.confidence)
        ? (plate.confidence * 100).toFixed(1)
        : "",
      plate.lines.join(" / "),
      (plate.intervals || [])
        .map((item) => `${item.start}-${item.end}`)
        .join("; "),
    ]);
  const blob = new Blob(
    ["\ufeff", rows.map((row) => row.map(cell).join(",")).join("\r\n")],
    { type: "text/csv;charset=utf-8;" },
  );
  const url = URL.createObjectURL(blob);
  const anchor = node("a");
  anchor.href = url;
  anchor.download = "danh-sach-bien-so.csv";
  anchor.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

for (const tab of document.querySelectorAll(".tab")) {
  tab.addEventListener("click", () => setKind(tab.dataset.kind));
  tab.addEventListener("keydown", (event) => {
    if (["ArrowLeft", "ArrowRight", "Home", "End"].includes(event.key)) {
      event.preventDefault();
      const kind =
        event.key === "Home"
          ? "image"
          : event.key === "End"
            ? "video"
            : state.kind === "image"
              ? "video"
              : "image";
      setKind(kind);
      $(`${kind}-tab`).focus();
    }
  });
}
for (const id of ["choose-file", "drop-zone"])
  $(id).addEventListener("click", () => $("file-input").click());
$("file-input").addEventListener("change", (event) =>
  chooseFile(event.target.files[0]),
);
$("clear-file").addEventListener("click", clearFile);
$("recognize").addEventListener("click", recognize);
$("cancel").addEventListener("click", cancel);
$("copy-result").addEventListener("click", copyResult);
$("export-csv").addEventListener("click", exportCsv);
for (const type of ["dragenter", "dragover"])
  $("drop-zone").addEventListener(type, (event) => {
    event.preventDefault();
    if (!state.busy) $("drop-zone").classList.add("drag-over");
  });
for (const type of ["dragleave", "drop"])
  $("drop-zone").addEventListener(type, (event) => {
    event.preventDefault();
    $("drop-zone").classList.remove("drag-over");
  });
$("drop-zone").addEventListener("drop", (event) => {
  if (event.dataTransfer.files.length > 1)
    notify(
      "Mỗi lần xử lý một tệp. Một tệp có thể chứa nhiều biển số.",
      "warning",
    );
  else chooseFile(event.dataTransfer.files[0]);
});
$("result-image").addEventListener("error", () => {
  if (state.file)
    notify(
      "Không hiển thị được ảnh. Hãy chọn ảnh hợp lệ hoặc thử lại.",
      "error",
    );
});
$("result-video").addEventListener("error", () => {
  if (state.file && !state.result)
    notify(
      "Trình duyệt chưa phát được định dạng này. Bạn vẫn có thể gửi video để máy chủ xử lý và chuyển sang MP4.",
      "warning",
    );
});
window.addEventListener("beforeunload", () => {
  if (state.preview) URL.revokeObjectURL(state.preview);
});

async function checkConnection() {
  try {
    const response = await fetch("/api/health", {
      signal: AbortSignal.timeout(8000),
    });
    if (!response.ok) throw new Error();
    const health = await response.json();
    state.maxBytes = health.max_upload_bytes;
    state.maxVideoSeconds = health.max_video_seconds;
    $("file-hint").textContent =
      `${state.kind === "video" ? "MP4, MOV, AVI, MKV, WEBM" : "JPG, PNG, WEBP, BMP"} · tối đa ${Math.round(state.maxBytes / 1024 / 1024)} MB`;
    $("connection-status").textContent = health.models_present
      ? "Máy chủ sẵn sàng"
      : "Máy chủ đã kết nối · thiếu trọng số mô hình";
    if (!health.models_present)
      notify(
        "Chưa đủ trọng số mô hình. Bạn vẫn có thể chọn tệp và xem trước.",
        "warning",
      );
    if (health.classifier_warning) notify(health.classifier_warning, "warning");
  } catch {
    $("connection-status").textContent = "Chưa kết nối máy chủ";
    notify(
      location.protocol === "file:"
        ? "Hãy mở giao diện qua FastAPI tại http://127.0.0.1:8000 để chạy nhận diện."
        : "Không kết nối được máy chủ. Hãy tải lại trang sau vài giây.",
      "warning",
    );
  }
}
checkConnection();
