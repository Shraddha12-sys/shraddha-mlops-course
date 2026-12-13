import hashlib
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
import yaml

logger = logging.getLogger("fleet.validate")


class ValidationError(Exception):
    """Raised when a batch fails schema or integrity validation."""


def load_schema(schema_path: Path = Path("config/schema.yaml")) -> dict:
    with open(schema_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def normalize_vehicle_id(series: pd.Series) -> pd.Series:
    """Standardize vehicle IDs (trim whitespace, uppercase, unify separators)."""
    return (
        series.astype(str)
        .str.strip()
        .str.upper()
        .str.replace(r"[\s_]+", "-", regex=True)
    )


def remediate_known_schema_shifts(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """Explicitly handle documented upstream schema shifts; log every action."""
    actions: List[str] = []
    out = df.copy()

    # 2025-10 unit & column shift: Fahrenheit -> Celsius
    if "max_engine_temp_f" in out.columns:
        temp_c = (pd.to_numeric(out["max_engine_temp_f"], errors="coerce") - 32.0) * (5.0 / 9.0)
        if "max_engine_temp_c" in out.columns:
            out["max_engine_temp_c"] = out["max_engine_temp_c"].combine_first(temp_c)
        else:
            out["max_engine_temp_c"] = temp_c
        out = out.drop(columns=["max_engine_temp_f"])
        actions.append("Converted max_engine_temp_f -> max_engine_temp_c ((F - 32) * 5/9)")

    # 2025-07 extra column: drop undocumented firmware_version after logging
    if "firmware_version" in out.columns:
        out = out.drop(columns=["firmware_version"])
        actions.append("Dropped unexpected column: firmware_version")

    for act in actions:
        logger.warning("[REMEDIATION] %s", act)
    return out, actions


def validate_and_clean_table(
    df: pd.DataFrame, table_name: str, schema: dict, strict: bool = True
) -> Tuple[pd.DataFrame, Dict]:
    """Check schema, ranges, duplicates, and strip PII. Fails loudly on schema drift."""
    spec = schema[table_name]
    required = set(spec["required_columns"])
    actual = set(df.columns) - {"_source_file"}

    missing_cols = sorted(required - actual)
    extra_cols = sorted(actual - required)
    if missing_cols or extra_cols:
        msg = (
            f"[{table_name}] Schema mismatch! "
            f"Missing: {missing_cols} | Unexpected: {extra_cols}"
        )
        logger.error(msg)
        if strict:
            raise ValidationError(msg)

    cleaned = df.copy()

    # 1. Strip PII immediately so it never enters processed data or logs
    for pii_col in schema.get("pii_columns", []):
        if pii_col in cleaned.columns:
            cleaned = cleaned.drop(columns=[pii_col])

    # 2. Standardize IDs and parse dates
    if "vehicle_id" in cleaned.columns:
        cleaned["vehicle_id"] = normalize_vehicle_id(cleaned["vehicle_id"])

    date_cols = [c for c in ("date", "last_service_date", "repair_date") if c in cleaned.columns]
    for col in date_cols:
        cleaned[col] = pd.to_datetime(cleaned[col], format="mixed", errors="coerce")

    # 3. Drop exact duplicates on primary key (keep last)
    pk = spec["primary_key"]
    dup_count = int(cleaned.duplicated(subset=pk).sum())
    if dup_count > 0:
        logger.warning("[%s] Dropping %d duplicate rows on %s", table_name, dup_count, pk)
        cleaned = cleaned.drop_duplicates(subset=pk, keep="last")

    # 4. Check numeric ranges (coerce impossible values to NaN for pipeline imputation)
    out_of_range: Dict[str, int] = {}
    for col, (low, high) in spec.get("ranges", {}).items():
        if col not in cleaned.columns:
            continue
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")
        bad_mask = cleaned[col].notna() & ((cleaned[col] < low) | (cleaned[col] > high))
        bad_count = int(bad_mask.sum())
        if bad_count > 0:
            out_of_range[col] = bad_count
            logger.warning(
                "[%s] %d impossible values in %s (outside [%s, %s]) -> set to NaN",
                table_name,
                bad_count,
                col,
                low,
                high,
            )
            cleaned.loc[bad_mask, col] = pd.NA

    # 5. Validate categorical flags
    if table_name == "repairs" and "planned" in cleaned.columns:
        cleaned["planned"] = cleaned["planned"].astype(str).str.strip().str.upper()
        bad_flags = cleaned.loc[~cleaned["planned"].isin(spec["allowed_planned"]), "planned"]
        if len(bad_flags) > 0:
            raise ValidationError(
                f"[repairs] Invalid 'planned' values found: {bad_flags.unique().tolist()}"
            )

    report = {
        "table": table_name,
        "rows_in": len(df),
        "rows_out": len(cleaned),
        "duplicates_removed": dup_count,
        "out_of_range_nullified": out_of_range,
        "missing_counts": {
            k: int(v) for k, v in cleaned.isna().sum().items() if v > 0
        },
    }
    return cleaned, report


def save_versioned_snapshot(
    tables: Dict[str, pd.DataFrame],
    reports: List[Dict],
    processed_root: Path = Path("data/processed"),
) -> Path:
    """Write a versioned dataset snapshot + manifest.json for reproducible rollback."""
    hasher = hashlib.sha256()
    for name in sorted(tables.keys()):
        hasher.update(
            pd.util.hash_pandas_object(tables[name], index=False).values.tobytes()
        )
    data_hash = hasher.hexdigest()[:10]
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    version_id = f"v_{ts}_{data_hash}"

    out_dir = processed_root / version_id
    out_dir.mkdir(parents=True, exist_ok=True)

    for name, df in tables.items():
        df.to_parquet(out_dir / f"{name}.parquet", index=False)

    manifest = {
        "version_id": version_id,
        "created_at_utc": ts,
        "data_sha256_prefix": data_hash,
        "validation_reports": reports,
    }
    with open(out_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    (processed_root / "LATEST").write_text(version_id, encoding="utf-8")
    logger.info("Saved versioned dataset snapshot: %s", out_dir)
    return out_dir