"""Stage 0.6: join transcripts + sections + targets into data/processed/calls.parquet,
assign the time split (both reports) and the unseen-company split (final report only), and write a CEO hand-check sample.

Kept calls have valid prices and non-empty CEO text (a CEO was found).
Columns used downstream:
  split_time     train / dev / test by call year
  split_company  train / dev / test_seen / test_unseen / unused  (final report, F4)

Usage: python -m src.data.build_calls
"""
import json

import numpy as np
import pandas as pd

from src.config import (CALLS_PATH, DATA_LOGS, DEV_YEARS, HELDOUT_COMPANY_FRAC, INTERIM, PROCESSED,
                        SECTIONS_PATH, SPLIT_SEED, TEST_YEARS, TRAIN_YEARS, TRANSCRIPTS_PATH)


def time_split(year: int) -> str:
    if year in TRAIN_YEARS:
        return "train"
    if year in DEV_YEARS:
        return "dev"
    if year in TEST_YEARS:
        return "test"
    return "unused"


def main():
    meta = pd.read_parquet(TRANSCRIPTS_PATH, columns=["call_id", "symbol", "company_name", "company_id",
                                                       "call_dt", "call_date", "year", "quarter"])
    sections = pd.read_parquet(SECTIONS_PATH)
    targets = pd.read_parquet(INTERIM / "targets.parquet")
    df = meta.merge(sections, on="call_id").merge(targets, on="call_id")
    log = {"joined": len(df), "price_status": df["status"].value_counts().to_dict()}

    df = df[df["status"] == "ok"].copy()
    log["valid_prices"] = len(df)
    df = df[df["ceo_word_count"] > 0].copy()
    log["ceo_found"] = len(df)
    df["call_year"] = df["call_date"].dt.year
    df["split_time"] = df["call_year"].map(time_split)

    # unseen-company split (final report only): hold out a fixed random 20% of tickers
    rng = np.random.default_rng(SPLIT_SEED)
    tickers = np.array(sorted(df["symbol"].unique()))
    held = set(rng.choice(tickers, size=int(round(HELDOUT_COMPANY_FRAC * len(tickers))), replace=False))
    df["heldout_company"] = df["symbol"].isin(held)
    df["split_company"] = "unused"
    seen, unseen = ~df["heldout_company"], df["heldout_company"]
    df.loc[seen & (df.split_time == "train"), "split_company"] = "train"
    df.loc[seen & (df.split_time == "dev"), "split_company"] = "dev"
    df.loc[seen & (df.split_time == "test"), "split_company"] = "test_seen"
    df.loc[unseen & (df.split_time == "test"), "split_company"] = "test_unseen"

    df = df.drop(columns=["status"]).sort_values(["call_date", "symbol"]).reset_index(drop=True)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    df.to_parquet(CALLS_PATH, index=False)

    log.update({
        "n_tickers": int(df.symbol.nunique()),
        "n_heldout_tickers": len(held),
        "split_time_counts": df["split_time"].value_counts().to_dict(),
        "split_company_counts": df["split_company"].value_counts().to_dict(),
        "y_mean_by_split": df.groupby("split_time")["y"].mean().round(3).to_dict(),
    })
    DATA_LOGS.mkdir(parents=True, exist_ok=True)
    (DATA_LOGS / "3_build_log.json").write_text(json.dumps(log, indent=2, default=str))
    print(json.dumps(log, indent=2, default=str))

    # blank hand-check sheet: 50 random calls, with the intro text the CEO was found in
    # (the labeled sheet behind the report's hand check is data/manual/ceo_handcheck.csv)
    segs = pd.read_parquet(TRANSCRIPTS_PATH, columns=["call_id", "segments"]).set_index("call_id")["segments"]
    sample = df.sample(50, random_state=SPLIT_SEED)
    rows = []
    for r in sample.itertuples():
        intro = " ".join(s["text"] for s in json.loads(segs[r.call_id])[:4])[:1500]
        rows.append({"call_id": r.call_id, "company": r.company_name, "ceo_found": r.ceo_names,
                     "intro_text": intro, "correct (y/n)": ""})
    pd.DataFrame(rows).to_csv(DATA_LOGS / "ceo_handcheck_blank.csv", index=False)


if __name__ == "__main__":
    main()
