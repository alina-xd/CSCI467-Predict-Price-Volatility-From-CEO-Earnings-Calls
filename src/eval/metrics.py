"""Evaluation helpers shared by every model: RMSE and a standard results-JSON writer."""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import RESULTS


def rmse(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(np.sqrt(np.mean((y - p) ** 2)))


def save_run(name, config, metrics, predictions: pd.DataFrame | None = None, subdir="runs"):
    """Write results/<subdir>/<name>.json (+ predictions parquet)."""
    out = Path(RESULTS) / subdir
    out.mkdir(parents=True, exist_ok=True)
    rec = {"name": name, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "config": config, "metrics": metrics}
    (out / f"{name}.json").write_text(json.dumps(rec, indent=2, default=str))
    if predictions is not None:
        predictions.to_parquet(out / f"{name}.preds.parquet", index=False)
    return rec
