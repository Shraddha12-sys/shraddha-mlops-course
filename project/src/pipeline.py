import argparse
import json
import logging
from pathlib import Path

import pandas as pd

from src.features import build_features
from src.ingest import load_all_batches
from src.monitor import evaluate_batch_drift, save_drift_report
from src.train import run_training_and_sweep
from src.validate import (
    load_schema,
    remediate_known_schema_shifts,
    save_versioned_snapshot,
    validate_and_clean_table,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("fleet.pipeline")


def run_pipeline(
    raw_dir: Path,
    remediate: bool = False,
    run_drift: bool = True,
) -> None:
    logger.info("=== 1. INGESTION ===")
    raw = load_all_batches(raw_dir)

    logger.info("=== 2. VALIDATION & CLEANING ===")
    schema = load_schema()
    telemetry_raw = raw["telemetry"]
    remediation_log = []

    if remediate:
        telemetry_raw, remediation_log = remediate_known_schema_shifts(telemetry_raw)

    vehicles_clean, rep_v = validate_and_clean_table(raw["vehicles"], "vehicles", schema, strict=True)
    telemetry_clean, rep_t = validate_and_clean_table(telemetry_raw, "telemetry", schema, strict=True)
    repairs_clean, rep_r = validate_and_clean_table(raw["repairs"], "repairs", schema, strict=True)

    reports = [rep_v, rep_t, rep_r]
    if remediation_log:
        reports.append({"remediation_actions": remediation_log})

    logger.info("=== 3. VERSIONED SNAPSHOT ===")
    snapshot_dir = save_versioned_snapshot(
        {"vehicles": vehicles_clean, "telemetry": telemetry_clean, "repairs": repairs_clean},
        reports=reports,
    )

    logger.info("=== 4. TRAIN, SWEEP & REGISTER ===")
    decision = run_training_and_sweep(snapshot_dir)
    logger.info("Promotion decision: %s", json.dumps(decision, indent=2))

    if run_drift:
        logger.info("=== 5. MONTHLY DRIFT MONITORING (Jul-Dec vs Jan-Jun) ===")
        feat_df = build_features(telemetry_clean, vehicles_clean)
        feat_df["year_month"] = pd.to_datetime(feat_df["date"]).dt.to_period("M").astype(str)

        ref_df = feat_df.loc[feat_df["year_month"] <= "2025-06"]
        batch_months = sorted(m for m in feat_df["year_month"].unique() if m > "2025-06")

        drift_reports = [
            evaluate_batch_drift(ref_df, feat_df.loc[feat_df["year_month"] == m], m)
            for m in batch_months
        ]
        save_drift_report(drift_reports)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run end-to-end Fleet MLOps pipeline.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument(
        "--remediate",
        action="store_true",
        help="Apply documented schema/unit remediations (2025-07 firmware_version, 2025-10 temp F->C).",
    )
    parser.add_argument("--skip-drift", action="store_true")
    args = parser.parse_args()
    run_pipeline(args.raw_dir, remediate=args.remediate, run_drift=not args.skip_drift)