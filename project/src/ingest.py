import logging
import time
from pathlib import Path
from typing import Dict, List

import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("fleet.ingest")


def read_csv_with_retry(
    path: Path, max_retries: int = 3, backoff_sec: float = 0.5
) -> pd.DataFrame:
    """Read a CSV with retry logic; log and re-raise on permanent failure."""
    last_exc: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            df = pd.read_csv(path)
            logger.info("Loaded %s (%d rows, %d cols)", path.name, len(df), df.shape[1])
            return df
        except Exception as exc:
            last_exc = exc
            logger.warning(
                "Attempt %d/%d failed reading %s: %s",
                attempt,
                max_retries,
                path,
                exc,
            )
            if attempt < max_retries:
                time.sleep(backoff_sec * attempt)

    logger.error("Permanent read failure for %s after %d attempts", path, max_retries)
    raise RuntimeError(f"Failed to read {path}") from last_exc


def discover_files(raw_dir: Path) -> Dict[str, List[Path]]:
    """Find vehicles, telemetry, and repairs CSVs across history/ and batches/."""
    all_csvs = sorted(raw_dir.rglob("*.csv"))
    vehicles = [p for p in all_csvs if p.name == "vehicles.csv"]
    telemetry = [p for p in all_csvs if p.name.startswith("telemetry_")]
    repairs = [p for p in all_csvs if p.name.startswith("repairs_")]

    if not vehicles or not telemetry or not repairs:
        raise FileNotFoundError(
            f"Incomplete dataset under {raw_dir}: "
            f"vehicles={len(vehicles)}, telemetry={len(telemetry)}, repairs={len(repairs)}"
        )
    return {"vehicles": vehicles, "telemetry": telemetry, "repairs": repairs}


def load_all_batches(raw_dir: Path) -> Dict[str, pd.DataFrame]:
    """Load and concatenate all discovered files without modifying originals."""
    files = discover_files(raw_dir)
    vehicles_df = pd.concat(
        [read_csv_with_retry(p) for p in files["vehicles"]], ignore_index=True
    )
    telemetry_frames = []
    for p in files["telemetry"]:
        df = read_csv_with_retry(p)
        df["_source_file"] = p.name
        telemetry_frames.append(df)

    repair_frames = []
    for p in files["repairs"]:
        df = read_csv_with_retry(p)
        df["_source_file"] = p.name
        repair_frames.append(df)

    return {
        "vehicles": vehicles_df,
        "telemetry": pd.concat(telemetry_frames, ignore_index=True),
        "repairs": pd.concat(repair_frames, ignore_index=True),
    }