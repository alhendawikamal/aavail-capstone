import os
from flask import Flask, request, jsonify, send_from_directory
from model import model_train, model_predict

app = Flask(__name__)

@app.get("/health")
def health():
    return jsonify({"status": "ok"})

@app.post("/train")
def train():
    payload = request.get_json(silent=True) or {}
    mode = payload.get("mode", "prod")
    test = (mode == "test")

    model_version, metrics = model_train(test=test)
    return jsonify({"status": "trained", "model_version": model_version, "metrics": metrics})

@app.post("/predict")
def predict():
    payload = request.get_json(silent=True) or {}
    country = payload.get("country")
    year = payload.get("year")
    month = payload.get("month")
    day = payload.get("day")
    mode = payload.get("mode", "prod")
    test = (mode == "test")

    if not all([country, year, month, day]):
        return jsonify({"error": "Missing required fields: country, year, month, day"}), 400

    try:
        y_pred, conf, model_version = model_predict(country, year, month, day, test=test)
    except Exception as e:
        return jsonify({"error": str(e)}), 400

    return jsonify({
        "country": country,
        "date": f"{int(year):04d}-{int(month):02d}-{int(day):02d}",
        "prediction": y_pred,
        "confidence": conf,
        "model_version": model_version
    })

@app.get("/logfile/<path:filename>")
def logfile(filename):
    log_dir = os.environ.get("LOG_DIR", "logs")
    return send_from_directory(log_dir, filename, as_attachment=False)

if __name__ == "__main__":
    # Dockerfile EXPOSE 80
    app.run(host="0.0.0.0", port=80, debug=False)
