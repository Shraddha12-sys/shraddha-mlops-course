# Fleet Maintenance MLOps System

End-to-end local MLOps system for predicting whether a delivery vehicle will require an unplanned repair (`planned == "N"`) within the next 1 to 14 days, built on **synthetic fleet data supplied by the course** (200 vehicles, Jan–Dec 2025).

- **Model Card:** [`docs/model_card.md`](docs/model_card.md)
- **Threat Model:** [`docs/threat_model.md`](docs/threat_model.md)
- **Pre-committed Rules:** [`config/rules.yaml`](config/rules.yaml)
- **CI (Red Run — intentional failing check):** [https://github.blog/changelog/2025-09-19-deprecation-of-node-20-on-github-actions-runners/]
- **CI (Green Run — all tests passing):** [https://github.blog/changelog/2025-09-19-deprecation-of-node-20-on-github-actions-runners/]

---

## 1. Run From a Fresh Clone

### Prerequisites
- Python 3.12+, Git, and a local clone of the course repository (for raw CSV files).

### Setup & Data Fetch
Raw data is excluded from this repository via `.gitignore`. Copy the original CSVs without modifying them:

```bash
git clone <YOUR_REPO_URL>
cd <YOUR_REPO_NAME>

python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# macOS/Linux:        source .venv/bin/activate

pip install -r requirements.txt

# Copy history/ and batches/ from your local course repo into data/raw/
python scripts/fetch_data.py --course-repo /path/to/shraddha-mlops-course