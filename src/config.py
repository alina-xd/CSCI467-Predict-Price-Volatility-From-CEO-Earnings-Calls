"""Shared paths and constants. Every script imports from here so splits and
windows stay consistent across the midterm and final tracks."""
from pathlib import Path
import os

ROOT = Path(os.environ.get("PROJECT_ROOT", Path(__file__).resolve().parents[1]))
DATA = ROOT / "data"
RAW = DATA / "raw"
INTERIM = DATA / "interim"
PROCESSED = DATA / "processed"
MANUAL = DATA / "manual"                 # hand-made inputs, part of the repository
RESULTS = ROOT / "results"
DATA_LOGS = RESULTS / "data_pipeline"            # Stage 0 statistics + CEO hand-check sheet (shared)
MIDTERM_RESULTS = RESULTS / "midterm"            # M1, M2, M2-L2, L2 ablations (per split)
FINAL_RESULTS = RESULTS / "final"

HF_DIR = RAW / "hf"
PRICES_PATH = RAW / "prices" / "adj_close.parquet"
LM_DICT_PATH = RAW / "lm" / "LM_MasterDictionary.csv"
MODEL_NAME = "distilbert-base-uncased"
MODEL_DIR = RAW / "models" / MODEL_NAME          # local copy saved by src.final.download_assets

TRANSCRIPTS_PATH = INTERIM / "transcripts.parquet"   # filtered raw transcripts
SECTIONS_PATH = INTERIM / "sections.parquet"         # CEO / prepared / Q&A text per call
CALLS_PATH = PROCESSED / "calls.parquet"             # final modeling table (text + targets + splits)
LM_FEATURES_PATH = PROCESSED / "lm_features.parquet"

START_DATE = "2015-01-01"
END_DATE = "2024-12-31"

TRAIN_YEARS = range(2015, 2020)   # 2015-2019
DEV_YEARS = range(2020, 2022)     # 2020-2021
TEST_YEARS = range(2022, 2025)    # 2022-2024

HELDOUT_COMPANY_FRAC = 0.20       # unseen-company split, final report only
SPLIT_SEED = 467

TARGET_DAYS = 7      # volatility over trading days 1..7; day 1 = first trading day after the call date
PAST_DAYS = 30       # past volatility over the 30 trading days before the call date
