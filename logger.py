import os, uuid, json
from datetime import datetime

LOG_DIR = os.environ.get("LOG_DIR", "logs")
os.makedirs(LOG_DIR, exist_ok=True)

def _log_path(prefix: str, test: bool) -> str:
    return os.path.join(LOG_DIR, f"{prefix}-{'test' if test else 'prod'}.log")

def update_train_log(x_shape, eval_metrics, model_version, runtime, note="", test=False):
    record = {
        "id": str(uuid.uuid4()),
        "timestamp": datetime.utcnow().isoformat(),
        "x_shape": list(x_shape) if x_shape is not None else None,
        "eval": eval_metrics,
        "model_version": model_version,
        "note": note,
        "runtime": float(runtime),
    }
    with open(_log_path("train", test), "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")

def update_predict_log(y_pred, query, model_version, runtime, test=False):
    record = {
        "id": str(uuid.uuid4()),
        "timestamp": datetime.utcnow().isoformat(),
        "prediction": float(y_pred),
        "query": query,
        "model_version": model_version,
        "runtime": float(runtime),
    }
    with open(_log_path("predict", test), "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
