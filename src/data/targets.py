"""Stage 0.5: 7-day future log volatility (target) and 30-day past log
volatility (baseline feature) for every call.

Day 1 = the first trading day after the call date. Past volatility uses the 30
trading days before the call date. Returns are daily log returns of adjusted
closes. Writes data/interim/targets.parquet.

Usage: python -m src.data.targets
"""
import json

import numpy as np
import pandas as pd

from src.config import DATA_LOGS, INTERIM, PAST_DAYS, PRICES_PATH, TARGET_DAYS, TRANSCRIPTS_PATH


def log_vol(r: np.ndarray) -> float:
    return float(np.log(np.std(r, ddof=1)))


def main():
    calls = pd.read_parquet(TRANSCRIPTS_PATH, columns=["call_id", "symbol", "call_dt"])
    prices = pd.read_parquet(PRICES_PATH)
    symbol_map = json.loads((PRICES_PATH.parent / "symbol_map.json").read_text())["map"]

    trading_days = prices.index[prices["SPY"].notna()]
    prices = prices.loc[trading_days]
    rets = np.log(prices / prices.shift(1))

    rows = []
    for c in calls.itertuples(index=False):
        rec = {"call_id": c.call_id, "status": "ok"}
        yf_sym = symbol_map.get(c.symbol)
        day = c.call_dt.normalize()
        d0 = trading_days.searchsorted(day, side="left")   # first trading day >= call date
        d1 = trading_days.searchsorted(day, side="right")  # first trading day > call date
        rec["day1"] = trading_days[d1] if d1 < len(trading_days) else pd.NaT
        if yf_sym not in rets.columns:
            rec["status"] = "no_prices"
        elif d1 + TARGET_DAYS > len(trading_days) or d0 - PAST_DAYS < 1:
            rec["status"] = "out_of_range"
        else:
            r = rets[yf_sym].to_numpy()
            fut = r[d1 : d1 + TARGET_DAYS]
            past = r[d0 - PAST_DAYS : d0]
            if np.isnan(fut).any():
                rec["status"] = "missing_future"
            elif np.isnan(past).any():
                rec["status"] = "missing_past"
            elif np.std(fut) == 0 or np.std(past) == 0:
                rec["status"] = "log_undefined"  # zero volatility, log(0)
            else:
                rec["y"] = log_vol(fut)
                rec["pv30"] = log_vol(past)
        rows.append(rec)

    out = pd.DataFrame(rows)
    out.to_parquet(INTERIM / "targets.parquet", index=False)
    print(out["status"].value_counts())
    DATA_LOGS.mkdir(parents=True, exist_ok=True)
    (DATA_LOGS / "targets_status.json").write_text(json.dumps(out["status"].value_counts().to_dict(), indent=2))
    ok = out[out.status == "ok"]
    print(ok[["y", "pv30"]].describe())
    print("corr(y, pv30) =", round(ok["y"].corr(ok["pv30"]), 3))


if __name__ == "__main__":
    main()
