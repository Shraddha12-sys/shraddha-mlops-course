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

### 3. Fetch Course Data
Pull or locate the course repository (`project/data/history` and `project/data/batches`) and copy the raw CSV files without modifying the originals:

```bash
python scripts/fetch_data.py --course-repo /path/to/shraddha-mlops-course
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
| Batch scoring | `<N>` rows | `<X>` ms total | `<link or script>` |
| Single API call | 1 row | `<Y>` ms | Includes schema & API key check |

## Data Cleaning and Point-in-Time Rules

- **Raw data safety:** Original course files are never edited; cleaned outputs are written separately and versioned.
- **Messy data handling:** Document and test how your pipeline handles missing/impossible sensor values, duplicate rows, inconsistent IDs, and schema/unit/format changes across monthly batches.
- **Point-in-time target & leakage prevention:** A row on `date` predicts whether an unplanned repair (`planned == "N"`) occurs strictly between `date + 1 day` and `date + 14 days`; features use only data up to and including `date`, `driver_name` is excluded as PII, and rows in the final 14 days of the latest batch are handled without future leakage.
- **Preprocessing fit rule:** The single preprocessing pipeline is fitted on training data only and reused for validation, batch scoring, and API inference.

## Results and Decisions

### Baseline vs. Champion Model

State your pre-committed promotion rule from `config/rules.yaml` and link every metric to its MLflow run, script, or commit:

| Model | Validation Metric | Comparison / Rule Result | Evidence Link |
| --- | --- | --- | --- |
| Baseline | `<score>` | Reference model | `<link to run/commit>` |
| Champion | `<score>` | `<Promoted / Rejected per rule>` | `<link to run/commit>` |

### Monthly Batch and Drift Log (Jul–Dec 2025)

| Batch | Drift Findings | Alert Triggered? | Decision (`retrain` / `wait` / `fix the data`) | Evidence Link |
| --- | --- | --- | --- | --- |
| `2025-07` | `<summary>` | `<Yes/No>` | `<decision>` | `<link>` |
| `2025-08` | `<summary>` | `<Yes/No>` | `<decision>` | `<link>` |
| `2025-09` | `<summary>` | `<Yes/No>` | `<decision>` | `<link>` |
| `2025-10` | `<summary>` | `<Yes/No>` | `<decision>` | `<link>` |
| `2025-11` | `<summary>` | `<Yes/No>` | `<decision>` | `<link>` |
| `2025-12` | `<summary>` | `<Yes/No>` | `<decision>` | `<link>` |

### Honest Limitations

- **Synthetic data only:** Trained and evaluated on synthetic course data, not real-world fleet operations.
- **No same-day breakdown prediction or driver evaluation:** Targets unplanned repairs 1–14 days ahead and must not be used to judge individual drivers.
- **Unseen shifts:** Performance can degrade if new monthly batches introduce unmodeled sensor shifts or schema changes before retraining or data fixes.


### AI Assistance Disclosure

- AI tools were used for drafting code and debugging, and all outputs, rules, tests, and results were reviewed and verified locally.
```
