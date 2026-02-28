import os, time, json
import numpy as np
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from cslib import fetch_data, to_daily_ts, engineer_features, make_supervised
from logger import update_train_log, update_predict_log

MODEL_DIR = os.environ.get("MODEL_DIR", "models")
os.makedirs(MODEL_DIR, exist_ok=True)

# You can expand this list based on your EDA findings.
COUNTRIES_DEFAULT = ["all", "united kingdom", "germany", "eire", "usa", "singapore"]

def _safe(tag: str) -> str:
    return tag.lower().replace(" ", "_")

def _model_path(tag: str) -> str:
    return os.path.join(MODEL_DIR, f"model_{_safe(tag)}.joblib")

def _meta_path(tag: str) -> str:
    return os.path.join(MODEL_DIR, f"meta_{_safe(tag)}.json")

def model_train(data_dir="data/cs-train", countries=None, test=False):
    """Train a country-specific model (and an 'all' model).

    Returns: (model_version:int, metrics:dict)
    """
    t0 = time.time()
    df = fetch_data(data_dir)
    if countries is None:
        countries = COUNTRIES_DEFAULT

    metrics_out = {}
    model_version = int(time.time())

    for c in countries:
        ts = to_daily_ts(df, c)
        feat = engineer_features(ts)
        X, y, dates = make_supervised(feat)

        n = len(X)
        if n < 50:
            raise ValueError(f"Not enough engineered rows for {c}: {n}")

        split = int(n * 0.8)
        X_tr, X_va = X.iloc[:split], X.iloc[split:]
        y_tr, y_va = y[:split], y[split:]

        model = RandomForestRegressor(
            n_estimators=250,
            random_state=42,
            n_jobs=-1
        )
        model.fit(X_tr, y_tr)

        pred = model.predict(X_va)
        mae = float(mean_absolute_error(y_va, pred))

        joblib.dump(model, _model_path(c))
        meta = {
            "country": c,
            "model_version": model_version,
            "mae": mae,
            "feature_columns": list(X.columns),
            "valid_dates": list(dates),
        }
        with open(_meta_path(c), "w", encoding="utf-8") as f:
            json.dump(meta, f)

        metrics_out[c] = {"mae": mae, "n_rows": int(n)}

    runtime = time.time() - t0
    update_train_log(
        x_shape=(len(df), len(df.columns)),
        eval_metrics=metrics_out,
        model_version=model_version,
        runtime=runtime,
        note="trained country models (30-day forward revenue target)",
        test=test,
    )
    return model_version, metrics_out

def model_load(countries=None):
    if countries is None:
        countries = COUNTRIES_DEFAULT
    models, metas = {}, {}
    for c in countries:
        mp, jp = _model_path(c), _meta_path(c)
        if os.path.exists(mp) and os.path.exists(jp):
            models[c] = joblib.load(mp)
            with open(jp, "r", encoding="utf-8") as f:
                metas[c] = json.load(f)
    if not models:
        raise FileNotFoundError("No trained models found. Call /train first.")
    return models, metas

def _normalize_country(country: str, keys):
    c = country.strip().lower()
    for k in keys:
        if k.lower() == c:
            return k
    # allow 'uk' shortcut
    if c == "uk":
        for k in keys:
            if k.lower() == "united kingdom":
                return k
    raise ValueError(f"Unsupported country '{country}'. Supported: {list(keys)}")

def model_predict(country, year, month, day, data_dir="data/cs-train", test=False):
    t0 = time.time()
    models, metas = model_load()

    key = _normalize_country(country, models.keys())
    target_date = f"{int(year):04d}-{int(month):02d}-{int(day):02d}"

    # Rebuild engineered table and select the feature row for target_date.
    df = fetch_data(data_dir)
    ts = to_daily_ts(df, key)
    feat = engineer_features(ts)
    X, _, dates = make_supervised(feat)

    idx = np.where(dates == target_date)[0]
    if len(idx) == 0:
        raise ValueError(f"Date {target_date} not available for country={key}.")

    row = X.iloc[idx[0]:idx[0]+1]
    y_pred = float(models[key].predict(row)[0])
    model_version = metas[key]["model_version"]
    runtime = time.time() - t0

    update_predict_log(
        y_pred=y_pred,
        query={"country": key, "date": target_date},
        model_version=model_version,
        runtime=runtime,
        test=test
    )

    # Simple confidence proxy: +/- 1.96 * MAE
    mae = float(metas[key].get("mae", 0.0))
    conf = {"lower": max(0.0, y_pred - 1.96 * mae), "upper": y_pred + 1.96 * mae}
    return y_pred, conf, model_version
