import os, json
import pandas as pd

LOG_DIR = os.environ.get("LOG_DIR", "logs")

def read_jsonl(path):
    rows = []
    if not os.path.exists(path):
        return pd.DataFrame()
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return pd.DataFrame(rows)

def main():
    pred = read_jsonl(os.path.join(LOG_DIR, "predict-prod.log"))
    train = read_jsonl(os.path.join(LOG_DIR, "train-prod.log"))

    print("=== Monitoring Summary ===")
    if not pred.empty:
        print(f"Predict requests: {len(pred)}")
        print("Avg predict runtime (s):", float(pred["runtime"].mean()))
        print("Predictions by model version:")
        print(pred.groupby("model_version")["prediction"].describe())

    if not train.empty:
        print(f"Train events: {len(train)}")
        print("Avg train runtime (s):", float(train["runtime"].mean()))

    if pred.empty and train.empty:
        print("No prod logs found yet. Run API, call /train and /predict.")
        print("Tip: logs are at logs/train-prod.log and logs/predict-prod.log")

if __name__ == "__main__":
    main()
