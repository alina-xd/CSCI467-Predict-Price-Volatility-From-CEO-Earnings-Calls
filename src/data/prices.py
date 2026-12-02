"""Stage 0.4: download daily adjusted closes for every ticker in the filtered
transcripts plus SPY, and cache them as one wide parquet (date x ticker).

Run this on a machine with internet (CARC compute nodes have none), then copy
data/raw/prices/ to the cluster.

Usage: python -m src.data.prices [--retry-missing]
"""
import argparse
import json
import time

import pandas as pd
import yfinance as yf

from src.config import DATA_LOGS, PRICES_PATH, TRANSCRIPTS_PATH

PRICE_START = "2014-09-01"
PRICE_END = "2025-03-31"

def yf_symbol(sym: str) -> str:
    return sym.replace(".", "-")  # yfinance spelling of class shares, e.g. BRK.B -> BRK-B


def download(tickers, batch=50, pause=2.0):
    frames = []
    for i in range(0, len(tickers), batch):
        chunk = tickers[i : i + batch]
        for attempt in range(3):
            try:
                data = yf.download(
                    chunk, start=PRICE_START, end=PRICE_END, auto_adjust=True,
                    progress=False, threads=True, group_by="column",
                )
                close = data["Close"] if isinstance(data.columns, pd.MultiIndex) else data[["Close"]].rename(columns={"Close": chunk[0]})
                frames.append(close)
                break
            except Exception as e:  # network hiccups / rate limits
                print(f"batch {i} attempt {attempt}: {e}")
                time.sleep(10 * (attempt + 1))
        print(f"{min(i + batch, len(tickers))}/{len(tickers)} tickers")
        time.sleep(pause)
    wide = pd.concat(frames, axis=1)
    return wide.loc[:, ~wide.columns.duplicated()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--retry-missing", action="store_true", help="only re-download tickers with no data")
    args = ap.parse_args()

    symbols = sorted(pd.read_parquet(TRANSCRIPTS_PATH, columns=["symbol"])["symbol"].unique())
    mapping = {s: yf_symbol(s) for s in symbols}
    wanted = sorted(set(mapping.values()) | {"SPY"})

    PRICES_PATH.parent.mkdir(parents=True, exist_ok=True)
    if args.retry_missing and PRICES_PATH.exists():
        old = pd.read_parquet(PRICES_PATH)
        have = set(old.columns[old.notna().any()])
        todo = [t for t in wanted if t not in have]
        print(f"retrying {len(todo)} tickers")
        new = download(todo) if todo else pd.DataFrame(index=old.index)
        wide = old.drop(columns=[c for c in new.columns if c in old.columns]).join(new, how="outer")
    else:
        wide = download(wanted)

    wide.index = pd.to_datetime(wide.index).tz_localize(None)
    wide = wide.sort_index()
    wide.to_parquet(PRICES_PATH)

    have = set(wide.columns[wide.notna().any()])
    missing = [s for s, t in mapping.items() if t not in have]
    report = {"n_symbols": len(symbols), "n_with_prices": len(symbols) - len(missing), "missing": missing}
    (PRICES_PATH.parent / "symbol_map.json").write_text(json.dumps({"map": mapping, **report}, indent=2))
    DATA_LOGS.mkdir(parents=True, exist_ok=True)
    (DATA_LOGS / "prices_coverage.json").write_text(json.dumps(report, indent=2))
    print(f"prices for {report['n_with_prices']}/{len(symbols)} symbols; missing {len(missing)}")


if __name__ == "__main__":
    main()
