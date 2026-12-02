"""Shared inputs of the final-report models: one table with the target, the splits and
the numeric features, plus the evaluation helpers used by all final-report scripts.

Numeric feature groups (all computed before or on the call date):
  PV        pv30                       past volatility (the baseline's input)
  LM        8 Loughran-McDonald features over all of the CEO's words
  STRUCT    CEO words and share in the prepared remarks and in the Q&A, number of questions

Splits:
  time      train 2015-19 / dev 2020-21 / test 2022-24
  company   the same years with 20% of tickers held out: train / dev / test_seen / test_unseen
"""
import numpy as np
import pandas as pd

from src.config import CALLS_PATH, FINAL_RESULTS, LM_FEATURES_PATH
from src.eval.metrics import rmse, save_run
from src.final.metrics import paired_bootstrap
from src.midterm.linear import LM, STRUCTURAL

PV = ["pv30"]
STRUCT = STRUCTURAL
SPLITS = {
    "time": ("split_time", ["train", "dev", "test"]),
    "company": ("split_company", ["train", "dev", "test_seen", "test_unseen"]),
}
PRED_DIR = FINAL_RESULTS / "predictions"


def load_table():
    calls = pd.read_parquet(CALLS_PATH, columns=["call_id", "symbol", "company_name", "call_date", "call_year", "y",
                                                 "split_time", "split_company"] + PV)
    return calls.merge(pd.read_parquet(LM_FEATURES_PATH), on="call_id")


def parts(df, split):
    col, names = SPLITS[split]
    return {p: df[df[col] == p] for p in names}


def evaluate(name, split, preds, config, subdir, ref_preds=None):
    """preds: part -> (frame with y, pred array). Saves metrics (+ paired bootstrap vs the
    baseline M1 and, if given, a reference model) and the per-call predictions."""
    metrics, rows = {}, []
    for part, (d, p) in preds.items():
        m = {"rmse": rmse(d.y, p), "n": int(len(d))}
        if part != "train":
            m["vs_M1"] = paired_bootstrap(d.y, p, d.pv30)
            if ref_preds is not None:
                ref = ref_preds.set_index("call_id").loc[d.call_id, "pred"].to_numpy()
                m["vs_ref"] = paired_bootstrap(d.y, p, ref)
        metrics[part] = m
        rows.append(pd.DataFrame({"call_id": d.call_id.to_numpy(), "part": part, "y": d.y.to_numpy(), "pred": p}))
    save_run(f"{split}__{name}", config, metrics, subdir=subdir)
    pred = pd.concat(rows, ignore_index=True)
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    pred.to_parquet(PRED_DIR / f"{split}__{name}.parquet", index=False)
    return metrics, pred


def load_pred(split, name):
    return pd.read_parquet(PRED_DIR / f"{split}__{name}.parquet")


def fmt_metrics(metrics):
    return ", ".join(f"{p}={m['rmse']:.4f}" for p, m in metrics.items())


def seed_everything(seed):
    import random

    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
