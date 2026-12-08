"""Local FastAPI server. Run: python -m uvicorn backend.main:app --host 127.0.0.1."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from copy import deepcopy
from pathlib import Path
from threading import Event, Lock
import json
import logging
import shutil
import time
import uuid
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from .config import settings
from .errors import ProcessingCancelled
from .prediction_log import build_prediction_log

logger = logging.getLogger(__name__)
prediction_logger = logging.getLogger("uvicorn.error.predictions")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
TERMINAL = {"completed", "failed", "cancelled"}


class JobStore:
    def __init__(self):
        self.jobs = {}
        self.lock = Lock()
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="recognition")
        self.engine = None

    def update(self, job_id, **changes):
        with self.lock:
            self.jobs[job_id].update(changes)

    def snapshot(self, job_id):
        with self.lock:
            if job_id not in self.jobs:
                raise HTTPException(404, "Không tìm thấy tác vụ. Tác vụ có thể đã hết hạn hoặc máy chủ đã khởi động lại.")
            return deepcopy({key: value for key, value in self.jobs[job_id].items() if key != "cancel"})

    def cleanup(self):
        threshold = time.time() - settings.retention_hours * 3600
        with self.lock:
            done = sorted((job for job in self.jobs.values() if job["status"] in TERMINAL), key=lambda j: j["created_at"])
            overflow = {job["id"] for job in done[:-30]}
            expired = [key for key, job in self.jobs.items()
                       if job["status"] in TERMINAL and (job["created_at"] < threshold or key in overflow)]
            for key in expired:
                self.jobs.pop(key)
                shutil.rmtree(settings.runtime_dir / key, ignore_errors=True)

    def run(self, job_id, source, folder):
        event = self.jobs[job_id]["cancel"]
        try:
            if event.is_set():
                raise ProcessingCancelled()
            self.update(job_id, status="processing", message="Đang nạp mô hình…", progress=1)
            if self.engine is None:
                from .pipeline import RecognitionEngine
                self.engine = RecognitionEngine()
            if event.is_set():
                raise ProcessingCancelled()
            updater = lambda value, text: self.update(job_id, progress=round(value, 2), message=text)
            method = self.engine.process_image if self.jobs[job_id]["kind"] == "image" else self.engine.process_video
            started = time.perf_counter()
            result = method(source, folder, updater, event)
            elapsed_ms = (time.perf_counter() - started) * 1000
            if event.is_set():
                raise ProcessingCancelled()
            config = json.loads(Path(__file__).with_name("model_config.json").read_text(encoding="utf-8"))
            prediction_log = build_prediction_log(result, elapsed_ms, config["architecture"])
            (folder / "prediction.json").write_text(
                json.dumps(prediction_log, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            result["prediction_log"] = prediction_log
            result["prediction_log_url"] = f"/media/{folder.name}/prediction.json"
            prediction_logger.info("Prediction job %s: %s", job_id,
                                   json.dumps(prediction_log, ensure_ascii=False))
            self.update(job_id, status="completed", progress=100, message="Đã xử lý xong", result=result)
        except ProcessingCancelled:
            self.update(job_id, status="cancelled", message="Đã hủy xử lý")
            shutil.rmtree(folder, ignore_errors=True)
        except Exception as exc:
            logger.exception("Recognition job %s failed", job_id)
            msg = str(exc) if isinstance(exc, ValueError) else "Lỗi hệ thống khi xử lý tệp."
            self.update(job_id, status="failed", error=msg, message="Xử lý thất bại")
            shutil.rmtree(folder, ignore_errors=True)
        finally:
            source.unlink(missing_ok=True)


@asynccontextmanager
async def lifespan(app):
    settings.runtime_dir.mkdir(parents=True, exist_ok=True)
    # Remove expired artifacts from earlier local runs, never model files.
    for child in settings.runtime_dir.iterdir():
        if child.is_dir() and len(child.name) == 32 and all(c in "0123456789abcdef" for c in child.name):
            if child.stat().st_mtime < time.time() - settings.retention_hours * 3600:
                shutil.rmtree(child, ignore_errors=True)
    app.state.store = JobStore()
    yield
    store = app.state.store
    with store.lock:
        for job in store.jobs.values():
            job["cancel"].set()
    store.executor.shutdown(wait=True, cancel_futures=True)


app = FastAPI(title="Nhận diện biển số", version="0.1.0", lifespan=lifespan)
settings.runtime_dir.mkdir(parents=True, exist_ok=True)
app.mount("/media", StaticFiles(directory=settings.runtime_dir), name="media")
app.mount("/assets", StaticFiles(directory=settings.frontend_dir / "assets"), name="assets")


@app.get("/api/health")
def health():
    files = [settings.models_dir / "plate_detector.pt", settings.models_dir / "character_detector.pt",
             settings.models_dir / "resnet_training/best_model.pth"]
    config = json.loads(Path(__file__).with_name("model_config.json").read_text(encoding="utf-8"))
    architecture_verified = config.get("architecture_verified", False)
    warning = ""
    if not config["training_config_verified"]:
        warning = ("Đã đối chiếu kiến trúc classifier với notebook huấn luyện; "
                   "chưa xác minh đầy đủ bước chuẩn bị dataset và độ chính xác trên tập kiểm thử."
                   if architecture_verified else
                   "Cấu hình classifier cần đối chiếu với mã huấn luyện trước khi đánh giá độ chính xác.")
    return {"status": "ok", "models_present": all(path.is_file() and path.stat().st_size > 0 for path in files),
            "classifier_verified": config["training_config_verified"],
            "classifier_architecture_verified": architecture_verified,
            "classifier_warning": warning,
            "max_upload_bytes": settings.max_upload_bytes, "max_video_seconds": settings.max_video_seconds,
            "video_inference_fps": settings.video_inference_fps}


@app.post("/api/jobs", status_code=202)
async def create_job(request: Request, file: UploadFile = File(...), kind: str = Form(...)):
    extension = Path(file.filename or "").suffix.lower()
    if kind not in ("image", "video") or extension not in (IMAGE_EXTENSIONS if kind == "image" else VIDEO_EXTENSIONS):
        raise HTTPException(415, "Loại tệp không phù hợp. Hãy chọn ảnh JPG/PNG/WEBP/BMP hoặc video MP4/MOV/AVI/MKV/WEBM.")
    store = request.app.state.store
    store.cleanup()
    job_id = uuid.uuid4().hex
    event = Event()
    with store.lock:
        if sum(job["status"] not in TERMINAL for job in store.jobs.values()) >= 4:
            raise HTTPException(429, "Đã có nhiều tác vụ đang chờ. Vui lòng thử lại sau.")
        store.jobs[job_id] = {"id": job_id, "kind": kind, "status": "uploading", "progress": 0,
                              "message": "Đang nhận tệp…", "created_at": time.time(),
                              "result": None, "error": None, "cancel": event}
    folder = settings.runtime_dir / job_id
    folder.mkdir()
    source = folder / f"input{extension}"
    try:
        size = 0
        with source.open("wb") as output:
            while chunk := await file.read(1024 * 1024):
                if await request.is_disconnected():
                    raise HTTPException(400, "Kết nối tải tệp đã đóng.")
                size += len(chunk)
                if size > settings.max_upload_bytes:
                    raise HTTPException(413, f"Tệp vượt giới hạn {settings.max_upload_bytes // 1024 // 1024} MB.")
                output.write(chunk)
        if size == 0:
            raise HTTPException(400, "Tệp tải lên đang trống.")
        store.update(job_id, status="queued", message="Đang chờ xử lý…")
        store.executor.submit(store.run, job_id, source, folder)
        return {"id": job_id, "status": "queued"}
    except BaseException:
        store.update(job_id, status="failed", message="Tải tệp chưa hoàn tất")
        shutil.rmtree(folder, ignore_errors=True)
        raise
    finally:
        await file.close()


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str, request: Request):
    return request.app.state.store.snapshot(job_id)


@app.delete("/api/jobs/{job_id}")
def cancel_job(job_id: str, request: Request):
    store = request.app.state.store
    with store.lock:
        job = store.jobs.get(job_id)
        if job is None:
            raise HTTPException(404, "Không tìm thấy tác vụ.")
        if job["status"] not in TERMINAL:
            job["cancel"].set()
            job["message"] = "Đang hủy xử lý…"
    return {"id": job_id, "message": "Đã nhận yêu cầu hủy"}


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(settings.frontend_dir / "index.html")


@app.get("/styles.css", include_in_schema=False)
def stylesheet():
    return FileResponse(settings.frontend_dir / "styles.css", media_type="text/css")


@app.get("/app.js", include_in_schema=False)
def javascript():
    return FileResponse(settings.frontend_dir / "app.js", media_type="text/javascript")
