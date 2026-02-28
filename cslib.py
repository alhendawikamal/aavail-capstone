import os, glob
import pandas as pd
import numpy as np

# ---- Data ingestion ----
def fetch_data(data_dir: str) -> pd.DataFrame:
    """Load all JSON files in a directory and normalize column names.

    Expected columns (after normalization):
      - invoice_date (datetime)
      - country (str)
      - revenue (float)
    Optional:
      - invoice_id
      - total_views
    """
    files = glob.glob(os.path.join(data_dir, "*.json"))
    if not files:
        raise FileNotFoundError(f"No JSON files found in: {data_dir}")

    dfs = []
    for fp in files:
        df = pd.read_json(fp)
        df.columns = [c.strip().lower() for c in df.columns]

        rename_map = {
            "invoice": "invoice_id",
            "invoiceno": "invoice_id",
            "invoice_id": "invoice_id",
            "invoicedate": "invoice_date",
            "invoice_date": "invoice_date",
            "customerid": "customer_id",
            "streamid": "stream_id",
            "countryname": "country",
            "country": "country",
            "total_views": "total_views",
            "stream_views": "total_views",
        }
        for k, v in rename_map.items():
            if k in df.columns and v not in df.columns:
                df = df.rename(columns={k: v})

        if "invoice_date" not in df.columns:
            raise ValueError(f"Missing invoice_date in {fp}")
        if "country" not in df.columns:
            raise ValueError(f"Missing country in {fp}")
        if "revenue" not in df.columns:
            raise ValueError(f"Missing revenue in {fp}")

        df["invoice_date"] = pd.to_datetime(df["invoice_date"])
        dfs.append(df)

    out = pd.concat(dfs, ignore_index=True).sort_values("invoice_date")
    return out

# ---- Time series conversion ----
def to_daily_ts(df: pd.DataFrame, country: str) -> pd.DataFrame:
    d = df.copy()
    if country != "all":
        d = d[d["country"].astype(str).str.lower() == country.lower()]

    d["date"] = d["invoice_date"].dt.floor("D")

    agg = d.groupby("date").agg(
        revenue=("revenue", "sum"),
        purchases=("invoice_id", "nunique") if "invoice_id" in d.columns else ("revenue", "size"),
        total_views=("total_views", "sum") if "total_views" in d.columns else ("revenue", "size"),
    ).reset_index()

    full = pd.date_range(agg["date"].min(), agg["date"].max(), freq="D")
    agg = agg.set_index("date").reindex(full).fillna(0.0)
    agg.index.name = "date"
    agg = agg.reset_index()
    return agg

# ---- Feature engineering ----
def engineer_features(ts: pd.DataFrame) -> pd.DataFrame:
    df = ts.copy().sort_values("date")

    for lag in [1, 7, 14, 28]:
        df[f"revenue_lag{lag}"] = df["revenue"].shift(lag)
        df[f"views_lag{lag}"] = df["total_views"].shift(lag)
        df[f"purch_lag{lag}"] = df["purchases"].shift(lag)

    df["revenue_roll7_mean"] = df["revenue"].rolling(7).mean()
    df["revenue_roll28_mean"] = df["revenue"].rolling(28).mean()

    df["dow"] = df["date"].dt.dayofweek
    df["month"] = df["date"].dt.month

    # Target: sum of next 30 days revenue
    df["y"] = df["revenue"].rolling(30).sum().shift(-30)

    df = df.dropna().reset_index(drop=True)
    return df

def make_supervised(df_feat: pd.DataFrame):
    X = df_feat.drop(columns=["date", "y"])
    y = df_feat["y"].values
    dates = df_feat["date"].dt.strftime("%Y-%m-%d").values
    return X, y, dates
