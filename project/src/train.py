import json
import logging
from pathlib import Path
from typing import Dict, List, Tuple

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import yaml
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import Pipeline

from src.features import ALL_FEATURES, build_features, build_labels, make_preprocessor

logger = logging.getLogger("fleet.train")

MODEL_NAME = "fleet_unplanned_repair_model"


def load_rules(path: Path = Path("config/rules.yaml")) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def evaluate_cv(
    estimator, X: pd.DataFrame, y: pd.Series, cv: RepeatedStratifiedKFold
) -> Dict[str, np.ndarray]:
    """Run repeated stratified CV; preprocessor is fit strictly inside each fold."""
    roc_scores, pr_scores, f1_scores = [], [], []
    for train_idx, val_idx in cv.split(X, y):
        pipe = Pipeline(
            steps=[("prep", make_preprocessor()), ("clf", estimator)]
        )
        pipe.fit(X.iloc[train_idx], y.iloc[train_idx])
        probs = pipe.predict_proba(X.iloc[val_idx])[:, 1]
        preds = (probs >= 0.5).astype(int)

        roc_scores.append(roc_auc_score(y.iloc[val_idx], probs))
        pr_scores.append(average_precision_score(y.iloc[val_idx], probs))
        f1_scores.append(f1_score(y.iloc[val_idx], preds, zero_division=0))

    return {
        "roc_auc": np.array(roc_scores),
        "average_precision": np.array(pr_scores),
        "f1": np.array(f1_scores),
    }


def check_promotion_rule(
    candidate_scores: Dict[str, np.ndarray],
    reference_scores: Dict[str, np.ndarray],
    rules: dict,
) -> Tuple[bool, Dict]:
    """Apply pre-committed promotion rule from config/rules.yaml."""
    pr = rules["promotion_rule"]
    cand_roc = float(candidate_scores["roc_auc"].mean())
    ref_roc = float(reference_scores["roc_auc"].mean())
    roc_gain = cand_roc - ref_roc

    cand_ap = float(candidate_scores["average_precision"].mean())
    ref_ap = float(reference_scores["average_precision"].mean())
    ap_drop = ref_ap - cand_ap

    _, p_val = stats.ttest_rel(
        candidate_scores["roc_auc"], reference_scores["roc_auc"]
    )
    p_val = float(p_val) if not np.isnan(p_val) else 1.0

    passed_gain = roc_gain >= pr["min_primary_metric_gain"]
    passed_ap = ap_drop <= pr["max_secondary_metric_drop"]
    passed_sig = (not pr["require_paired_significance"]) or (
        p_val < pr["significance_alpha"] and roc_gain > 0
    )

    promote = bool(passed_gain and passed_ap and passed_sig)
    details = {
        "promote": promote,
        "candidate_roc_auc": round(cand_roc, 4),
        "reference_roc_auc": round(ref_roc, 4),
        "roc_auc_gain": round(roc_gain, 4),
        "candidate_pr_auc": round(cand_ap, 4),
        "reference_pr_auc": round(ref_ap, 4),
        "pr_auc_drop": round(ap_drop, 4),
        "paired_t_p_value": round(p_val, 6),
    }
    return promote, details


def run_training_and_sweep(
    snapshot_dir: Path,
    rules_path: Path = Path("config/rules.yaml"),
    experiment_name: str = "fleet-maintenance",
    output_dir: Path = Path("artifacts"),
) -> Dict:
    """Train baseline, run nested-MLflow hyperparameter sweep, apply promotion rule."""
    rules = load_rules(rules_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    vehicles = pd.read_parquet(snapshot_dir / "vehicles.parquet")
    telemetry = pd.read_parquet(snapshot_dir / "telemetry.parquet")
    repairs = pd.read_parquet(snapshot_dir / "repairs.parquet")

    feat_df = build_features(telemetry, vehicles)
    labeled_df, y = build_labels(
        feat_df, repairs, horizon_days=rules["target"]["horizon_days"]
    )
    X = labeled_df[ALL_FEATURES]

    cv = RepeatedStratifiedKFold(
        n_splits=rules["evaluation"]["n_splits"],
        n_repeats=rules["evaluation"]["n_repeats"],
        random_state=rules["evaluation"]["random_state"],
    )

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment(experiment_name)

    sweep_rows: List[Dict] = []

    with mlflow.start_run(run_name=f"train_{snapshot_dir.name}") as parent_run:
        mlflow.log_param("dataset_version", snapshot_dir.name)
        mlflow.log_param("n_rows_labeled", len(X))
        mlflow.log_param("positive_rate", round(float(y.mean()), 4))

        # 1. Baseline
        with mlflow.start_run(run_name="baseline_logreg", nested=True):
            baseline_clf = LogisticRegression(max_iter=500, class_weight="balanced")
            base_scores = evaluate_cv(baseline_clf, X, y, cv)
            mlflow.log_param("model_family", "LogisticRegression_baseline")
            mlflow.log_metric("roc_auc_mean", float(base_scores["roc_auc"].mean()))
            mlflow.log_metric("pr_auc_mean", float(base_scores["average_precision"].mean()))
            mlflow.log_metric("f1_mean", float(base_scores["f1"].mean()))
            sweep_rows.append(
                {
                    "trial": "baseline_logreg",
                    "roc_auc": float(base_scores["roc_auc"].mean()),
                    "pr_auc": float(base_scores["average_precision"].mean()),
                    "f1": float(base_scores["f1"].mean()),
                }
            )

        # 2. Hyperparameter Sweep (Bonus Extra: nested MLflow runs)
        candidates = [
            (
                "rf_d6_n100",
                RandomForestClassifier(
                    n_estimators=100, max_depth=6, class_weight="balanced", random_state=42, n_jobs=-1
                ),
                {"family": "RandomForest", "n_estimators": 100, "max_depth": 6},
            ),
            (
                "rf_d10_n200",
                RandomForestClassifier(
                    n_estimators=200, max_depth=10, class_weight="balanced", random_state=42, n_jobs=-1
                ),
                {"family": "RandomForest", "n_estimators": 200, "max_depth": 10},
            ),
            (
                "hgb_lr05_d4",
                HistGradientBoostingClassifier(
                    learning_rate=0.05, max_depth=4, max_iter=150, random_state=42
                ),
                {"family": "HistGB", "learning_rate": 0.05, "max_depth": 4, "max_iter": 150},
            ),
            (
                "hgb_lr10_d6",
                HistGradientBoostingClassifier(
                    learning_rate=0.10, max_depth=6, max_iter=200, random_state=42
                ),
                {"family": "HistGB", "learning_rate": 0.10, "max_depth": 6, "max_iter": 200},
            ),
        ]

        best_name, best_clf, best_scores = "baseline_logreg", baseline_clf, base_scores

        for name, clf, params in candidates:
            with mlflow.start_run(run_name=f"sweep_{name}", nested=True):
                scores = evaluate_cv(clf, X, y, cv)
                mlflow.log_params(params)
                mlflow.log_metric("roc_auc_mean", float(scores["roc_auc"].mean()))
                mlflow.log_metric("roc_auc_std", float(scores["roc_auc"].std()))
                mlflow.log_metric("pr_auc_mean", float(scores["average_precision"].mean()))
                mlflow.log_metric("f1_mean", float(scores["f1"].mean()))

                sweep_rows.append(
                    {
                        "trial": name,
                        "roc_auc": float(scores["roc_auc"].mean()),
                        "pr_auc": float(scores["average_precision"].mean()),
                        "f1": float(scores["f1"].mean()),
                    }
                )
                if scores["roc_auc"].mean() > best_scores["roc_auc"].mean():
                    best_name, best_clf, best_scores = name, clf, scores

        # Save sweep comparison table as artifact
        sweep_df = pd.DataFrame(sweep_rows).sort_values("roc_auc", ascending=False)
        sweep_csv = output_dir / f"sweep_{snapshot_dir.name}.csv"
        sweep_df.to_csv(sweep_csv, index=False)
        mlflow.log_artifact(str(sweep_csv))

        # 3. Apply promotion rule against baseline
        promote, decision = check_promotion_rule(best_scores, base_scores, rules)
        decision["best_trial"] = best_name
        mlflow.log_dict(decision, "promotion_decision.json")

        # Fit final winning pipeline on all labeled data
        final_clf = best_clf if promote else baseline_clf
        final_pipe = Pipeline(steps=[("prep", make_preprocessor()), ("clf", final_clf)])
        final_pipe.fit(X, y)

        mlflow.sklearn.log_model(
            sk_model=final_pipe,
            artifact_path="model",
            registered_model_name=MODEL_NAME,
        )

        # Assign @champion alias to the latest registered version
        client = mlflow.tracking.MlflowClient()
        versions = client.search_model_versions(f"name='{MODEL_NAME}'")
        latest_v = max(versions, key=lambda v: int(v.version))
        client.set_registered_model_alias(MODEL_NAME, "champion", latest_v.version)

        decision["registered_version"] = latest_v.version
        decision["parent_run_id"] = parent_run.info.run_id
        logger.info("Training complete: %s", json.dumps(decision, indent=2))
        return decision