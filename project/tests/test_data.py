import pandas as pd
import pytest

from src.features import ALL_FEATURES, build_features, build_labels
from src.validate import ValidationError, load_schema, validate_and_clean_table


def _sample_tables():
    vehicles = pd.DataFrame(
        [
            {
                "vehicle_id": "V-001",
                "vehicle_type": "van",
                "make": "Ford",
                "model_year": 2021,
                "depot": "North",
                "fuel_type": "diesel",
            }
        ]
    )
    dates = pd.date_range("2025-01-01", periods=30, freq="D")
    telemetry = pd.DataFrame(
        {
            "date": dates,
            "vehicle_id": "V-001",
            "driver_id": "D-1",
            "driver_name": "Jane Doe",
            "odometer_km": [10000 + i * 100 for i in range(30)],
            "km_today": 100.0,
            "engine_hours_today": 4.0,
            "idle_min": 20.0,
            "avg_speed_kmh": 50.0,
            "harsh_brake_count": 1,
            "harsh_accel_count": 1,
            "max_engine_temp_c": 90.0,
            "min_oil_pressure_kpa": 300.0,
            "min_battery_v": 12.6,
            "min_tire_pressure_kpa": 240.0,
            "fuel_l_per_100km": 11.0,
            "active_fault_codes": 0,
            "cargo_load_pct": 50.0,
            "ambient_temp_c": 10.0,
            "last_service_date": "2024-12-01",
            "last_service_odometer_km": 8000.0,
        }
    )
    repairs = pd.DataFrame(
        [
            {
                "repair_id": "R-1",
                "vehicle_id": "V-001",
                "repair_date": "2025-01-10",
                "repair_type": "alternator",
                "planned": "N",
                "cost_usd": 500.0,
                "downtime_days": 1,
            }
        ]
    )
    return vehicles, telemetry, repairs


def test_pii_excluded_from_features_and_cleaned_data():
    vehicles, telemetry, _ = _sample_tables()
    schema = load_schema()
    cleaned, _ = validate_and_clean_table(telemetry, "telemetry", schema, strict=True)
    assert "driver_name" not in cleaned.columns

    feat = build_features(cleaned, vehicles)
    assert "driver_name" not in feat.columns
    assert "driver_name" not in ALL_FEATURES


def test_label_censoring_and_no_same_day_leakage():
    vehicles, telemetry, repairs = _sample_tables()
    feat = build_features(telemetry, vehicles)
    labeled, y = build_labels(feat, repairs, horizon_days=14)

    # Last 14 days of a 30-day span must be excluded (right-censored)
    assert len(labeled) == 999
    # Repair is on Jan 10: Jan 1..Jan 9 should be 1, Jan 10 (same day) should be 0
    jan9_idx = labeled.index[labeled["date"] == pd.Timestamp("2025-01-09")][0]
    jan10_idx = labeled.index[labeled["date"] == pd.Timestamp("2025-01-10")][0]
    assert y.loc[jan9_idx] == 1
    assert y.loc[jan10_idx] == 0


def test_schema_shift_fails_loudly():
    _, telemetry, _ = _sample_tables()
    bad_df = telemetry.rename(columns={"max_engine_temp_c": "max_engine_temp_f"})
    schema = load_schema()
    with pytest.raises(ValidationError):
        validate_and_clean_table(bad_df, "telemetry", schema, strict=True)