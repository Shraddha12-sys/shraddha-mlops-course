from pathlib import Path
import pandas as pd
import pytest

from src.ingest import read_csv_with_retry
from src.validate import normalize_vehicle_id, remediate_known_schema_shifts


def test_read_csv_retry_fails_loudly_on_missing_file(tmp_path: Path):
    missing = tmp_path / "does_not_exist.csv"
    with pytest.raises(RuntimeError):
        read_csv_with_retry(missing, max_retries=2, backoff_sec=0.01)


def test_fahrenheit_to_celsius_remediation():
    df = pd.DataFrame({"max_engine_temp_f": [212.0, 32.0], "firmware_version": ["1.0", "1.0"]})
    out, actions = remediate_known_schema_shifts(df)
    assert "max_engine_temp_c" in out.columns
    assert "max_engine_temp_f" not in out.columns
    assert "firmware_version" not in out.columns
    assert pytest.approx(out["max_engine_temp_c"].tolist(), abs=1e-4) == [100.0, 0.0]
    assert len(actions) == 2


def test_normalize_vehicle_id():
    s = pd.Series([" v_001 ", "v 002", "V-003"])
    assert normalize_vehicle_id(s).tolist() == ["V-001", "V-002", "V-003"]