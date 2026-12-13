from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC_FEATURES: List[str] = [
    "odometer_km",
    "km_today",
    "engine_hours_today",
    "idle_min",
    "avg_speed_kmh",
    "harsh_brake_count",
    "harsh_accel_count",
    "max_engine_temp_c",
    "min_oil_pressure_kpa",
    "min_battery_v",
    "min_tire_pressure_kpa",
    "fuel_l_per_100km",
    "active_fault_codes",
    "cargo_load_pct",
    "ambient_temp_c",
    "days_since_service",
    "km_since_service",
    "model_year",
    "temp_7d_mean",
    "faults_7d_sum",
    "harsh_brake_7d_sum",
]

CATEGORICAL_FEATURES: List[str] = [
    "vehicle_type",
    "make",
    "depot",
    "fuel_type",
]

ALL_FEATURES: List[str] = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def build_features(
    telemetry: pd.DataFrame, vehicles: pd.DataFrame
) -> pd.DataFrame:
    """Create strictly point-in-time features (readings <= date t only). No PII."""
    df = telemetry.copy()
    df = df.drop(columns=["driver_name", "driver_id"], errors="ignore")
    df["date"] = pd.to_datetime(df["date"])
    df["last_service_date"] = pd.to_datetime(df["last_service_date"], errors="coerce")

    df = df.sort_values(["vehicle_id", "date"]).reset_index(drop=True)

    df["days_since_service"] = (df["date"] - df["last_service_date"]).dt.days.clip(lower=0)
    df["km_since_service"] = (df["odometer_km"] - df["last_service_odometer_km"]).clip(lower=0)

    grouped = df.groupby("vehicle_id", group_keys=False)
    df["temp_7d_mean"] = grouped["max_engine_temp_c"].transform(
        lambda s: s.rolling(window=7, min_periods=1).mean()
    )
    df["faults_7d_sum"] = grouped["active_fault_codes"].transform(
        lambda s: s.rolling(window=7, min_periods=1).sum()
    )
    df["harsh_brake_7d_sum"] = grouped["harsh_brake_count"].transform(
        lambda s: s.rolling(window=7, min_periods=1).sum()
    )

    df = df.merge(vehicles, on="vehicle_id", how="left")
    return df


def build_labels(
    telemetry: pd.DataFrame,
    repairs: pd.DataFrame,
    horizon_days: int = 14,
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Build binary target y: unplanned repair (planned == 'N') in [date+1, date+horizon_days].
    Excludes rows within the final `horizon_days` of available data (right-censored).
    """
    tel = telemetry.copy()
    tel["date"] = pd.to_datetime(tel["date"])
    rep = repairs.copy()
    rep["repair_date"] = pd.to_datetime(rep["repair_date"])

    max_observed_date = max(tel["date"].max(), rep["repair_date"].max())
    cutoff_date = max_observed_date - pd.Timedelta(days=horizon_days)

    labeled_tel = tel.loc[tel["date"] <= cutoff_date].copy()

    unplanned = rep.loc[rep["planned"] == "N", ["vehicle_id", "repair_date"]]
    merged = labeled_tel[["vehicle_id", "date"]].merge(
        unplanned, on="vehicle_id", how="left"
    )
    merged["hit"] = (merged["repair_date"] > merged["date"]) & (
        merged["repair_date"] <= merged["date"] + pd.Timedelta(days=horizon_days)
    )
    hits = (
        merged.groupby(["vehicle_id", "date"], as_index=False)["hit"]
        .any()
        .rename(columns={"hit": "target"})
    )

    labeled_tel = labeled_tel.merge(hits, on=["vehicle_id", "date"], how="left")
    y = labeled_tel["target"].fillna(False).astype(int)
    return labeled_tel.drop(columns=["target"]), y


def make_preprocessor() -> ColumnTransformer:
    """Single sklearn preprocessor fitted strictly on training data (no train/serve skew)."""
    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, NUMERIC_FEATURES),
            ("cat", categorical_pipe, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )