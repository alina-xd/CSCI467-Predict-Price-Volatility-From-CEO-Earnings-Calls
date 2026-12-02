"""Midterm error analysis: fit M2 (linear regression, time split) on train, take a
random sample of dev calls, and list the ones with large errors together with the
price moves around the call, for manual inspection.

  large error   |y - y_hat| > dev RMSE of M2
  r1            log return on day 1 (the first trading day after the call date)
  max_abs_r     largest absolute daily return in days 1..7
  spy_y         SPY log volatility over the same days 1..7 (market-wide moves)

The sample is drawn once and its call_ids are kept in sample_ids.txt, so the manually
analyzed calls stay the same when the data or the model change; delete the file to redraw.
Writes results/midterm/error_analysis/{sample_ids.txt, dev_sample.csv, summary.json};
with --features other than "all", the outputs go to error_analysis_<features>/.
Usage: python -m src.midterm.error_analysis [--n 100] [--features all|all_total]
"""
import argparse
import json

import numpy as np
import pandas as pd

from src.config import CALLS_PATH, MIDTERM_RESULTS, PRICES_PATH, SPLIT_SEED, TARGET_DAYS
from src.eval.metrics import rmse
from src.midterm.linear import FEATURE_SETS, LinearModel, load


def window_returns(sample):
    prices = pd.read_parquet(PRICES_PATH)
    symbol_map = json.loads((PRICES_PATH.parent / "symbol_map.json").read_text())["map"]
    trading_days = prices.index[prices["SPY"].notna()]
    rets = np.log(prices.loc[trading_days] / prices.loc[trading_days].shift(1))
    rows = []
    for r in sample.itertuples():
        d1 = trading_days.get_loc(r.day1)
        fut = rets[symbol_map[r.symbol]].iloc[d1 : d1 + TARGET_DAYS].to_numpy()
        spy = rets["SPY"].iloc[d1 : d1 + TARGET_DAYS].to_numpy()
        rows.append({"call_id": r.call_id, "r1": fut[0], "max_abs_r": np.abs(fut).max(),
                     "spy_y": np.log(np.std(spy, ddof=1))})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--features", default="all", choices=["all", "all_total"])
    args = ap.parse_args()

    df = load()
    info = pd.read_parquet(CALLS_PATH, columns=["call_id", "symbol", "company_name", "call_date", "day1",
                                                "ceo_prepared_text"])
    df = df.merge(info, on="call_id")
    tr, dv = df[df.split_time == "train"], df[df.split_time == "dev"].copy()
    model = LinearModel(FEATURE_SETS[args.features]).fit(tr)
    dv["pred"] = model.predict(dv)
    dv["error"] = dv.y - dv.pred
    dev_rmse = rmse(dv.y, dv.pred)

    ids_path = MIDTERM_RESULTS / "error_analysis" / "sample_ids.txt"
    out = ids_path.parent if args.features == "all" else MIDTERM_RESULTS / f"error_analysis_{args.features}"
    out.mkdir(parents=True, exist_ok=True)
    if ids_path.exists():
        ids = set(ids_path.read_text().split())
        sample = dv[dv.call_id.isin(ids)]
        missing = ids - set(sample.call_id)
        assert not missing, f"sample calls no longer in dev: {sorted(missing)}"
    else:
        sample = dv.sample(args.n, random_state=SPLIT_SEED)
        ids_path.write_text("\n".join(sorted(sample.call_id)) + "\n")
    sample = sample.merge(window_returns(sample), on="call_id")
    sample["large_error"] = sample.error.abs() > dev_rmse
    sample["opening"] = sample.ceo_prepared_text.str.slice(0, 400).str.replace("\n", " ")
    cols = ["call_id", "company_name", "call_date", "y", "pred", "pv30", "error", "large_error", "r1",
            "max_abs_r", "spy_y", "lm_tone", "lm_uncertainty", "ceo_word_count", "opening"]
    sample = sample.sort_values("error")[cols]
    sample.to_csv(out / "dev_sample.csv", index=False)

    big = sample[sample.large_error]
    under, over, ok = big[big.error > 0], big[big.error < 0], sample[~sample.large_error]
    summary = {
        "features": args.features,
        "dev_rmse_M2": dev_rmse,
        "n_sample": len(sample),
        "n_large_error": len(big),
        "n_under_predicted": len(under),
        "n_over_predicted": len(over),
        "median_abs_r1": {"under": float(under.r1.abs().median()), "over": float(over.r1.abs().median()),
                          "small_error": float(ok.r1.abs().median())},
        "median_spy_y": {"under": float(under.spy_y.median()), "over": float(over.spy_y.median()),
                         "small_error": float(ok.spy_y.median())},
        "median_pv30": {"under": float(under.pv30.median()), "over": float(over.pv30.median()),
                        "small_error": float(ok.pv30.median())},
        "share_2020": {"under": float((pd.to_datetime(under.call_date).dt.year == 2020).mean()),
                       "over": float((pd.to_datetime(over.call_date).dt.year == 2020).mean()),
                       "small_error": float((pd.to_datetime(ok.call_date).dt.year == 2020).mean())},
        "corr_error_abs_r1": float(np.corrcoef(sample.error, sample.r1.abs())[0, 1]),
        "pred_sd": float(sample.pred.std()),
        "y_sd": float(sample.y.std()),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    pd.set_option("display.width", 250)
    print(big.drop(columns=["opening"]).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
