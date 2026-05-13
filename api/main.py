from threading import Lock
from uuid import uuid4

from fastapi import BackgroundTasks, FastAPI, File, HTTPException, UploadFile
from src.train import train as train_model
from src.predict import predict as predict_image
app = FastAPI(title = "Pneumonia API")

training_jobs = {}
training_jobs_lock = Lock()


def _create_training_job(epochs: int):
    job_id = uuid4().hex
    with training_jobs_lock:
        training_jobs[job_id] = {
            "job_id": job_id,
            "status": "running",
            "epochs": epochs,
            "current_epoch": 0,
            "progress": 0,
            "message": "Training started",
            "cancel_requested": False,
        }
    return job_id


def _update_training_job(job_id: str, **updates):
    with training_jobs_lock:
        if job_id in training_jobs:
            training_jobs[job_id].update(updates)


def _get_training_job(job_id: str):
    with training_jobs_lock:
        job = training_jobs.get(job_id)
        if job is None:
            return None
        return dict(job)


def _train_in_background(job_id: str, epochs: int):
    def on_stage(message, progress=None):
        updates = {"message": message}
        if progress is not None:
            updates["progress"] = progress
        _update_training_job(job_id, **updates)

    def on_epoch(epoch, logs):
        _update_training_job(
            job_id,
            current_epoch=epoch + 1,
            last_epoch_loss=float(logs.get("loss", 0.0)),
            last_epoch_accuracy=float(logs.get("accuracy", 0.0)),
        )

    def should_stop():
        job = _get_training_job(job_id)
        return bool(job and job.get("cancel_requested"))

    try:
        result = train_model(epochs, on_stage=on_stage, on_epoch=on_epoch, should_stop=should_stop)
        job = _get_training_job(job_id)
        if job and job.get("cancel_requested"):
            _update_training_job(
                job_id,
                status="cancelled",
                progress=min(job.get("progress", 0), 100),
                message="Training cancelled",
            )
        else:
            _update_training_job(
                job_id,
                status="completed",
                progress=100,
                message="Training complete",
                loss=float(result["loss"]),
                accuracy=float(result["accuracy"]),
            )
    except Exception as error:
        job = _get_training_job(job_id)
        if job and job.get("cancel_requested"):
            _update_training_job(
                job_id,
                status="cancelled",
                message="Training cancelled",
            )
        else:
            _update_training_job(
                job_id,
                status="failed",
                message="Training failed",
                error=str(error),
            )
@app.get("/")
def read_root():
    return {
        "title": "Pneumonia API",
        "description": "Pneumonia API",
        "version": "1.0",
        "routes": {

        }
    }

@app.get("/health")
def read_root():
    return {
        "status": "ok",
    }

@app.get("/train")
def train_route(background_tasks: BackgroundTasks, epochs: int = 5):
    job_id = _create_training_job(epochs)
    background_tasks.add_task(_train_in_background, job_id, epochs)
    return {
        "status": "started",
        "job_id": job_id,
        "epochs": epochs,
    }


@app.get("/train/status/{job_id}")
def train_status(job_id: str):
    job = _get_training_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Training job not found")
    return job


@app.post("/train/cancel/{job_id}")
def cancel_train(job_id: str):
    job = _get_training_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Training job not found")
    if job.get("status") not in {"running", "starting"}:
        return job

    _update_training_job(
        job_id,
        cancel_requested=True,
        status="cancelling",
        message="Cancellation requested",
    )
    return _get_training_job(job_id)
@app.post("/predict")
async def predict_route(file:UploadFile = File(...)):

    content = await file.read()
    result = predict_image(content)

    return {
        "prediction": result["result"],
        "confidence": result["confidence"],
        "raw_score": result["raw_score"],
        "threshold": result["threshold"],
    }




