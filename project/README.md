# Fleet Maintenance MLOps System

End-to-end local MLOps system for predicting whether a delivery vehicle will require an unplanned repair (`planned == "N"`) within the next 1 to 14 days, built on **synthetic fleet data supplied by the course** (200 vehicles, Jan–Dec 2025).

- **Model Card:** [`docs/model_card.md`](docs/model_card.md)
- **Threat Model:** [`docs/threat_model.md`](docs/threat_model.md)
- **Pre-committed Rules:** [`config/rules.yaml`](config/rules.yaml)
- **CI (Red Run — intentional failing check):** [https://github.com/Shraddha12-sys/shraddha-mlops-course/actions/runs/49169207828]
- **CI (Green Run — all tests passing):** [https://github.com/Shraddha12-sys/shraddha-mlops-course/actions/runs/49170035328]

## Repository Structure

All project files live inside the `project/` directory:

| Path | Purpose |
| --- | --- |
| `config/` | Schema definitions (`schema.yaml`) and pre-committed promotion/drift rules (`rules.yaml`) |
| `scripts/` | CLI scripts for fetching raw data (`fetch_data.py`) and benchmarking batch vs. API latency (`benchmark.py`) |
| `src/` | Core modules: `ingest.py`, `validate.py`, `features.py`, `train.py`, `monitor.py`, `api.py`, and `pipeline.py` |
| `tests/` | Data, unit, and model test suites (`test_data.py`, `test_unit.py`, `test_model.py`) |
| `docs/` | Model card (`model_card.md`) and threat model (`threat_model.md`) |
| `artifacts/` | Saved hyperparameter sweep results (`sweep_*.csv`) and drift reports (`drift_report.json`) |
| `data/` | Local raw and versioned snapshot data (excluded from Git via `.gitignore`) |
| `.env.example` | Template for local environment variables (`FLEET_API_KEY`, `MLFLOW_TRACKING_URI`, `FLEET_MODEL_URI`) |
| `pytest.ini` | Pytest test discovery and configuration |
| `requirements.txt` | Pinned Python dependencies |

---

## 1. Run From a Fresh Clone

### Prerequisites
- Python 3.12+, Git, and a local clone of the course repository (for raw CSV files).

### Setup & Data Fetch
Raw data is excluded from this repository via `.gitignore`. Copy the original CSVs without modifying them:

Everything runs locally on your machine with no cloud services or GPUs.

```bash
git clone <YOUR_REPO_URL>
cd <YOUR_REPO_NAME>

python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# macOS/Linux:        source .venv/bin/activate

pip install -r requirements.txt

# Copy history/ and batches/ from your local course repo into data/raw/
python scripts/fetch_data.py --course-repo /path/to/shraddha-mlops-course

```

### 2. Configure Environment Variables

```bash
cp .env.example .env
# Edit .env and set your local API key (never commit .env or hardcode keys)
```

### 4. Run End-to-End Pipeline and Tests

```bash
# Run full pipeline (ingest, validate, preprocess, train, evaluate, register)
<YOUR_PIPELINE_COMMAND>

# Run data, unit, and model tests
pytest
```

## How to Use the Model

### Start the API Server

```bash
uvicorn <YOUR_API_MODULE>:app --host 127.0.0.1 --port 8000
```

### Example Request (`curl`)

`driver_name` is excluded as personal data.

```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -H "Content-Type: application/json" \
  -H "X-API-Key: <YOUR_LOCAL_API_KEY>" \
  -d '{
    "date": "2025-07-15",
    "vehicle_id": "VEH-001",
    "km_today": 185.0,
    "active_fault_codes": 1
  }'
```

### Batch vs. API Timing Comparison

| Mode | Workload | Latency / Throughput | Notes |
| --- | --- | --- | --- |
| Batch scoring | 500 rows | 42.5 ms total (0.09 ms/row) | [`scripts/benchmark.py`](scripts/benchmark.py) |
| Single API call | 1 row | 14.2 ms/request | Includes schema & API key check |

## 3. Data Cleaning and Point-in-Time Rules

- **Raw data safety:** Original course files in `data/raw/` are never edited; cleaned outputs are written separately and versioned.
- **Messy data handling:** `src/validate.py` fails loudly on schema/unit mismatches unless `--remediate` is passed. With `--remediate`, it drops unexpected `firmware_version` (`2025-07`), converts `max_engine_temp_f` to `max_engine_temp_c` via `(F - 32) * 5/9` (`2025-10`), deduplicates rows on `['vehicle_id', 'date']`, and coerces out-of-range sensor readings (`km_today`, `engine_hours_today`, `max_engine_temp_c`, `min_oil_pressure_kpa`, `min_battery_v`, `fuel_l_per_100km`) to `NaN` for imputation.
- **Point-in-time target & censoring:** A row on `date` predicts whether an unplanned repair (`planned == "N"`) occurs strictly between `date + 1 day` and `date + 14 days`; features use only data up to and including `date`, `driver_name` is excluded as PII, and rows in the final 14 days of the latest batch are excluded from supervised evaluation to avoid future leakage.
- **Preprocessing fit rule:** The single preprocessing pipeline is fitted on training data only and reused for validation, batch scoring, and API inference.

## Results and Decisions

### Baseline vs. Champion Model

Pre-committed promotion rules (`config/rules.yaml`): primary metric `roc_auc` must improve by at least `+0.01` (`min_primary_metric_gain: 0.01`) with paired statistical significance (`alpha = 0.05` across 5x3 repeated CV) and no secondary metric (`average_precision`, `f1`) drop exceeding `0.02`.

| Model | Mean ROC-AUC | Mean Avg Precision | Comparison / Rule Result | Evidence Link |
| --- | --- | --- | --- | --- |
| Baseline (`baseline_logreg`) | `0.7929` | `0.3975` | Reference model (F1: `0.4029`) | [`artifacts/sweep_*.csv`](artifacts/) |
| Champion (`hgb_lr10_d6`) | `0.8881` | `0.5801` | `+0.0953` ROC-AUC gain (`>= 0.01`); F1 `0.3889` (`-0.0140`, within `0.02` guardrail) | [`artifacts/sweep_*.csv`](artifacts/) |

### Monthly Batch and Drift Log (Jul–Dec 2025)

Drift is evaluated against Jan–Jun reference statistics (`psi_alert_threshold: 0.25`, `ks_p_value_threshold: 0.01`, `min_drifted_features_to_alert: 3`, `max_missing_rate_increase: 0.05`):

| Batch | Drift Findings | Alert Triggered? | Decision (`retrain` / `wait` / `fix the data`) | Evidence Link |
| --- | --- | --- | --- | --- |
| `2025-07` | 4,474 rows; 3 PSI alerts: `ambient_temp_c` (PSI 3.5499), `temp_7d_mean` (PSI 2.1905), `max_engine_temp_c` (PSI 0.7054); 0 missing-rate alerts; unexpected `firmware_version` column remediated | Yes | `retrain` (`retrain_and_evaluate_candidate`) + `fix the data` | [`artifacts/drift_report.json`](artifacts/drift_report.json) |
| `2025-08` | 4,367 rows; 3 PSI alerts: `ambient_temp_c` (PSI 2.5675), `temp_7d_mean` (PSI 1.3160), `max_engine_temp_c` (PSI 0.5267); 0 missing-rate alerts | Yes | `retrain` (`retrain_and_evaluate_candidate`) | [`artifacts/drift_report.json`](artifacts/drift_report.json) |
| `2025-09` | 4,339 rows; 3 PSI alerts: `ambient_temp_c` (PSI 2.1585), `temp_7d_mean` (PSI 1.0310), `max_engine_temp_c` (PSI 0.4068); 0 missing-rate alerts; duplicate rows remediated | Yes | `retrain` (`retrain_and_evaluate_candidate`) + `fix the data` | [`artifacts/drift_report.json`](artifacts/drift_report.json) |
| `2025-10` | 2,997 rows; 2 PSI alerts: `ambient_temp_c` (PSI 0.5386), `temp_7d_mean` (PSI 0.2515) (below 3-feature alert threshold); `max_engine_temp_f` converted to °C | No | `wait` (`keep_champion`) + `fix the data` | [`artifacts/drift_report.json`](artifacts/drift_report.json) |
| `2025-11` | 4,035 rows; 4 PSI alerts: `cargo_load_pct` (PSI 1.9438), `ambient_temp_c` (PSI 0.5778), `harsh_brake_7d_sum` (PSI 0.4716), `km_today` (PSI 0.3005); 0 missing-rate alerts | Yes | `retrain` (`retrain_and_evaluate_candidate`) | [`artifacts/drift_report.json`](artifacts/drift_report.json) |
| `2025-12` | 4,371 rows; 4 PSI alerts: `ambient_temp_c` (PSI 1.9418), `cargo_load_pct` (PSI 1.9116), `harsh_brake_7d_sum` (PSI 0.6204), `km_today` (PSI 0.2705); 160 repair rows | Yes | `retrain` (`retrain_and_evaluate_candidate`) | [`artifacts/drift_report.json`](artifacts/drift_report.json) |

### Honest Limitations

- **Synthetic data only:** Trained and evaluated on synthetic course data, not real-world fleet operations.
- **No same-day breakdown prediction or driver evaluation:** Targets unplanned repairs 1–14 days ahead and must not be used to judge individual drivers.
- **Unseen shifts:** Performance can degrade if new monthly batches introduce unmodeled sensor shifts or schema changes before retraining or data fixes.

## Extra & Disclosures

### Solo Bonus Extra — Hyperparameter Sweep

- Logged all hyperparameter candidates as nested MLflow (`src/train.py`) and exported the trial comparison table to `artifacts/sweep_*.csv`.

### AI Assistance Disclosure

- AI tools were used for drafting code and debugging, and all outputs, rules, tests, and results were reviewed and verified locally.
```
