"""Final report error analysis (run after src.final.linear_final and src.final.heads --exp main).

1. Test RMSE of M1, M2, D1 and D2 by quintile of the absolute day-1 return (how much the
   stock moved right after the call).
2. Timing: the return on the call date itself ("day 0", which the target window excludes)
   and test RMSE by the time of day of the call (before the open, during trading hours,
   after the close).
3. The same 100 random dev calls as the midterm error analysis
   (data/manual/error_sample_ids.txt): large errors of the final model
   (|error| > its dev RMSE) and of M2, and how they overlap, for manual inspection.

Outputs: results/final/error_analysis/{summary.json, by_day1_move.csv, by_call_time.csv,
dev_sample.csv, test_pred_sample.csv}.
Usage: python -m src.final.error_analysis_final
"""
import json

import numpy as np
import pandas as pd

from src.config import CALLS_PATH, FINAL_RESULTS, MANUAL, PRICES_PATH
from src.eval.metrics import rmse
from src.final.data import load_pred, load_table
from src.final.heads import final_model
from src.midterm.error_analysis import window_returns

OUT = FINAL_RESULTS / "error_analysis"
MODELS = {"M1": "M1_baseline", "M2": "M2_linear", "D1": "D1_bert_pv30", "D2": "D2_bert_pv30_dict"}


def day0_returns(frame):
    """Log return on the call date itself (NaN if the call date is not a trading day)."""
    prices = pd.read_parquet(PRICES_PATH)
    symbol_map = json.loads((PRICES_PATH.parent / "symbol_map.json").read_text())["map"]
    days = prices.index[prices["SPY"].notna()]
    rets = np.log(prices.loc[days] / prices.loc[days].shift(1))
    out = []
    for r in frame.itertuples():
        d = pd.Timestamp(r.call_date).normalize()
        i = days.searchsorted(d, "left")
        out.append(rets[symbol_map[r.symbol]].iloc[i] if i < len(days) and days[i] == d else np.nan)
    return np.array(out)


def call_time(frame):
    h = frame.call_dt.dt.hour + frame.call_dt.dt.minute / 60
    return np.where(h < 9.5, "before open", np.where(h >= 16, "after close", "during market"))


def by_group(frame, col, extra=None):
    return frame.groupby(col, observed=True).apply(
        lambda d: pd.Series({"n": len(d), **(extra(d) if extra else {}), **{m: rmse(d.y, d[m]) for m in MODELS}}),
        include_groups=False)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    final = {v: k for k, v in MODELS.items()}[final_model()]
    df = load_table()
    for short, name in MODELS.items():
        df[short] = df.call_id.map(load_pred("time", name).set_index("call_id")["pred"])
    info = pd.read_parquet(CALLS_PATH, columns=["call_id", "day1", "call_dt"])
    ev = df[df.split_time.isin(["dev", "test"])].merge(info, on="call_id")
    ev = ev.merge(window_returns(ev), on="call_id")
    ev["abs_r1"], ev["r0"], ev["when"] = ev.r1.abs(), day0_returns(ev), call_time(ev)
    test = ev[ev.split_time == "test"].copy()

    test["move_q"] = pd.qcut(test.abs_r1, 5, labels=[f"Q{i}" for i in range(1, 6)])
    by_move = by_group(test, "move_q", lambda d: {"median_abs_r1": d.abs_r1.median()})
    by_move.to_csv(OUT / "by_day1_move.csv")
    by_time = by_group(test, "when", lambda d: {"median_abs_r0": d.r0.abs().median(),
                                                 "median_abs_r1": d.abs_r1.median()})
    by_time.to_csv(OUT / "by_call_time.csv")

    day0_reaction = (test.r0.abs() > 0.03) & (test.r0.abs() > 2 * test.abs_r1)

    # the 100 dev calls of the midterm error analysis
    ids = set((MANUAL / "error_sample_ids.txt").read_text().split())
    dev = ev[ev.split_time == "dev"]
    s = dev[dev.call_id.isin(ids)].copy()
    dev_rmse = {m: rmse(dev.y, dev[m]) for m in ("M2", final)}
    for m in ("M2", final):
        s[f"err_{m}"] = s.y - s[m]
        s[f"large_{m}"] = s[f"err_{m}"].abs() > dev_rmse[m]
    lf, ef = s[f"large_{final}"], s[f"err_{final}"]
    s.sort_values(f"err_{final}").to_csv(OUT / "dev_sample.csv", index=False)
    new = s[~s.large_M2 & lf]

    summary = {
        "final_model": MODELS[final],
        "dev_rmse": dev_rmse,
        "test_rmse": {m: rmse(test.y, test[m]) for m in MODELS},
        "sample_n": len(s),
        "large_final": int(lf.sum()), "large_M2": int(s.large_M2.sum()), "large_both": int((lf & s.large_M2).sum()),
        "fixed_by_final": int((s.large_M2 & ~lf).sum()), "new_in_final": len(new),
        "final_under": int((ef[lf] > 0).sum()), "final_over": int((ef[lf] < 0).sum()),
        "new_in_final_median_abs_r0": float(new.r0.abs().median()) if len(new) else None,
        "new_in_final_median_abs_r1": float(new.abs_r1.median()) if len(new) else None,
        "share_calls_before_close": float((ev.when != "after close").mean()),
        # reaction on the call date: |day-0 return| > 3% and more than twice |day-1 return| (test calls)
        "share_day0_reaction_test": {
            "after close": float(day0_reaction[test.when == "after close"].mean()),
            "before close": float(day0_reaction[test.when != "after close"].mean())},
        "corr_err_abs_r1_test": {m: float(np.corrcoef(test.y - test[m], test.abs_r1)[0, 1]) for m in ("M2", final)},
        "pred_sd_test": {m: float(test[m].std()) for m in MODELS}, "y_sd_test": float(test.y.std()),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    test.sample(1000, random_state=467)[["y", "M2", final]].round(4).to_csv(OUT / "test_pred_sample.csv", index=False)
    print(json.dumps(summary, indent=2))
    print(by_move.round(4).to_string())
    print(by_time.round(4).to_string())


if __name__ == "__main__":
    main()
