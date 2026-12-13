import os
import time
from pathlib import Path

import httpx
import mlflow.sklearn
import numpy as np
import pandas as pd
from dotenv import load_dotenv

from src.features import ALL_FEATURES, build_features

load_dotenv()

API_URL = os.getenv("FLEET_API_URL", "http://127.0.0.1:8000/predict")
API_KEY = os.getenv("FLEET_API_KEY", "dev-secret-key")
MODEL_URI = os.getenv("FLEET_MODEL_URI", "models:/fleet_unplanned_repair_model@champion")


def run_benchmark(n_rows: int = 100) -> None:
    latest = Path("data/processed/LATEST").read_text(encoding="utf-8").strip()
    snap = Path("data/processed") / latest

    vehicles = pd.read_parquet(snap / "vehicles.parquet")
    telemetry = pd.read_parquet(snap / "telemetry.parquet")
    feat_df = build_features(telemetry, vehicles)[ALL_FEATURES].dropna().head(n_rows)

    # 1. Batch inference timing
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    model = mlflow.sklearn.load_model(MODEL_URI)
    t0 = time.perf_counter()
    _ = model.predict_proba(feat_df)
    batch_ms = (time.perf_counter() - t0) * 1000

    # 2. Single-record API timing (over n_rows sequential calls)
    records = feat_df.to_dict(orient="records")
    latencies_ms = []
    with httpx.Client(timeout=15.0) as client:
        for rec in records:
            t1 = time.perf_counter()
            resp = client.post(
                API_URL,
                json={"records": [rec]},
                headers={"X-API-Key": API_KEY},
            )
            if resp.status_code != 200:
                raise RuntimeError(f"API error {resp.status_code}: {resp.text}")
            latencies_ms.append((time.perf_counter() - t1) * 1000)

    total_api_ms = sum(latencies_ms)
    print(f"\nBenchmark ({n_rows} rows):")
    print(f"- Batch (1 call, {n_rows} rows): {batch_ms:.2f} ms total ({batch_ms / n_rows:.3f} ms/row)")
    print(
        f"- API   ({n_rows} calls, 1 row each): {total_api_ms:.2f} ms total | "
        f"median={np.median(latencies_ms):.2f} ms | p95={np.percentile(latencies_ms, 95):.2f} ms"
    )


if __name__ == "__main__":
    run_benchmark()