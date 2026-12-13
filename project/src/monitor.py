import json
import logging
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import yaml
from scipy.stats import ks_2samp

from src.features import NUMERIC_FEATURES

logger = logging.getLogger("fleet.monitor")


def calculate_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Calculate Population Stability Index between reference and current arrays."""
    expected = expected[~np.isnan(expected)]
    actual = actual[~np.isnan(actual)]
    if len(expected) < 10 or len(actual) < 10:
        return 0.0

    quantiles = np.linspace(0, 100, bins + 1)
    edges = np.unique(np.percentile(expected, quantiles))
    if len(edges) < 3:
        return 0.0

    edges[0] = -np.inf
    edges[-1] = np.inf

    exp_counts, _ = np.histogram(expected, bins=edges)
    act_counts, _ = np.histogram(actual, bins=edges)

    eps = 1e-6
    exp_pct = np.clip(exp_counts / max(len(expected), 1), eps, None)
    act_pct = np.clip(act_counts / max(len(actual), 1), eps, None)
    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


def evaluate_batch_drift(
    reference_df: pd.DataFrame,
    batch_df: pd.DataFrame,
    batch_label: str,
    rules_path: Path = Path("config/rules.yaml"),
) -> Dict:
    """Run KS, PSI, and missing-rate checks against pre-committed alert rules."""
    with open(rules_path, "r", encoding="utf-8") as f:
        drift_rules = yaml.safe_load(f)["drift_alerts"]

    feature_results: List[Dict] = []
    psi_alerts: List[str] = []
    missing_alerts: List[str] = []

    cols_to_check = [
        c for c in NUMERIC_FEATURES if c in reference_df.columns and c in batch_df.columns
    ]

    for col in cols_to_check:
        ref_vals = pd.to_numeric(reference_df[col], errors="coerce")
        bat_vals = pd.to_numeric(batch_df[col], errors="coerce")

        ref_miss = float(ref_vals.isna().mean())
        bat_miss = float(bat_vals.isna().mean())
        miss_delta = bat_miss - ref_miss

        psi = calculate_psi(ref_vals.to_numpy(dtype=float), bat_vals.to_numpy(dtype=float))
        ref_clean = ref_vals.dropna().to_numpy(dtype=float)
        bat_clean = bat_vals.dropna().to_numpy(dtype=float)
        ks_stat, ks_p = (
            ks_2samp(ref_clean, bat_clean)
            if len(ref_clean) > 0 and len(bat_clean) > 0
            else (0.0, 1.0)
        )

        psi_breach = psi >= drift_rules["psi_alert_threshold"]
        miss_breach = miss_delta > drift_rules["max_missing_rate_increase"]

        if psi_breach:
            psi_alerts.append(col)
        if miss_breach:
            missing_alerts.append(col)

        feature_results.append(
            {
                "feature": col,
                "psi": round(psi, 4),
                "ks_stat": round(float(ks_stat), 4),
                "ks_p_value": round(float(ks_p), 6),
                "missing_delta": round(miss_delta, 4),
                "psi_alert": psi_breach,
            }
        )

    trigger_retrain = (
        len(psi_alerts) >= drift_rules["min_drifted_features_to_alert"]
        or len(missing_alerts) > 0
    )

    report = {
        "batch": batch_label,
        "rows": len(batch_df),
        "drifted_features_psi": psi_alerts,
        "missing_rate_alerts": missing_alerts,
        "alert_triggered": trigger_retrain,
        "recommended_action": "retrain_and_evaluate_candidate" if trigger_retrain else "keep_champion",
        "top_psi_features": sorted(feature_results, key=lambda r: r["psi"], reverse=True)[:5],
    }
    logger.info(
        "[DRIFT %s] alert=%s | psi_breaches=%d (%s) | action=%s",
        batch_label,
        trigger_retrain,
        len(psi_alerts),
        psi_alerts,
        report["recommended_action"],
    )
    return report


def save_drift_report(reports: List[Dict], out_path: Path = Path("artifacts/drift_report.json")) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(reports, f, indent=2)
    logger.info("Saved drift report to %s", out_path)