"""Final-report significance test: paired bootstrap of the RMSE difference of two models."""
import numpy as np

from src.eval.metrics import rmse


def paired_bootstrap(y, p_model, p_ref, n_boot=2000, seed=0):
    """Bootstrap CI for RMSE(model) - RMSE(ref). Negative means the model is better."""
    y, a, b = (np.asarray(v, float) for v in (y, p_model, p_ref))
    rng = np.random.default_rng(seed)
    n = len(y)
    ea, eb = (y - a) ** 2, (y - b) ** 2
    idx = rng.integers(0, n, size=(n_boot, n))
    diffs = np.sqrt(ea[idx].mean(1)) - np.sqrt(eb[idx].mean(1))
    point = rmse(y, a) - rmse(y, b)
    return {
        "delta_rmse": float(point),
        "ci_low": float(np.percentile(diffs, 2.5)),
        "ci_high": float(np.percentile(diffs, 97.5)),
        "p_not_better": float(np.mean(diffs >= 0)),
    }
