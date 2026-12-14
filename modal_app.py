import modal

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libgl1", "libglib2.0-0")
    .pip_install_from_requirements(
        "backend/requirements.txt",
        index_url="https://download.pytorch.org/whl/cpu",
        extra_index_url="https://pypi.org/simple",
    )
    .env({
        "OMP_NUM_THREADS": "2",
        "MKL_NUM_THREADS": "2",
        "YOLO_AUTOINSTALL": "false",
        "YOLO_CONFIG_DIR": "/tmp/Ultralytics",
    })
    .add_local_dir("backend", remote_path="/root/backend", ignore=["__pycache__", "test", "*.pyc", "requirements-dev.txt"])
    .add_local_dir("frontend", remote_path="/root/frontend")
)

app = modal.App("car-plate-recognition")


@app.function(
    image=image,
    cpu=2.0,
    memory=4096,
    max_containers=1,
    scaledown_window=300,
    timeout=900,
)
@modal.concurrent(max_inputs=50)
@modal.asgi_app(label="car-plate-recognition")
def web():
    from backend.src.main import app as fastapi_app

    return fastapi_app
