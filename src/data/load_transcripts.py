"""Stage 0.2: load the HF parquet, keep 2015-2024 calls, drop empty records,
and write data/interim/transcripts.parquet.

Usage: python -m src.data.load_transcripts
"""
import json

import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as ds

from src.config import DATA_LOGS, END_DATE, HF_DIR, INTERIM, START_DATE, TRANSCRIPTS_PATH

COLUMNS = ["symbol", "quarter", "year", "date", "structured_content", "company_name", "company_id"]


def main():
    files = sorted(HF_DIR.rglob("*.parquet"))
    files = [f for f in files if ".cache" not in f.parts]
    dset = ds.dataset(files, format="parquet")
    log = {"raw_rows": dset.count_rows()}

    day = pc.utf8_slice_codeunits(ds.field("date"), 0, 10)
    flt = (day >= START_DATE) & (day <= END_DATE)
    table = dset.to_table(columns=COLUMNS, filter=flt)
    df = table.to_pandas()
    log["in_date_range"] = len(df)

    # store segments as JSON strings: compact and robust across pandas/pyarrow versions
    df["segments"] = df["structured_content"].map(
        lambda segs: json.dumps([{"speaker": s["speaker"] or "", "text": s["text"] or ""} for s in (segs if segs is not None else [])])
    )
    df = df.drop(columns=["structured_content"])
    nonempty = df["segments"].map(lambda j: any(s["text"].strip() for s in json.loads(j)))
    df = df[nonempty].copy()
    log["nonempty"] = len(df)

    df["call_dt"] = pd.to_datetime(df["date"])
    df["call_date"] = df["call_dt"].dt.normalize()
    df = df.sort_values(["symbol", "call_dt"]).reset_index(drop=True)
    df["call_id"] = df["symbol"] + "_" + df["call_date"].dt.strftime("%Y%m%d")
    assert df["call_id"].is_unique

    INTERIM.mkdir(parents=True, exist_ok=True)
    df.to_parquet(TRANSCRIPTS_PATH, index=False)
    DATA_LOGS.mkdir(parents=True, exist_ok=True)
    (DATA_LOGS / "1_load_log.json").write_text(json.dumps(log, indent=2))
    print(json.dumps(log, indent=2))
    print(df.groupby(df["call_date"].dt.year).size())


if __name__ == "__main__":
    main()
