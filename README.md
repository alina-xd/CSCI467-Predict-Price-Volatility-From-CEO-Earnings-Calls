# Predicting Stock Volatility from CEO Earnings Calls

CSCI 467 final project, Alina Du and Chenyang Wang.

## 1. Introduction
In an earnings call, a company's CEO presents the quarter's results and answers analysts' questions, and the stock
often moves sharply afterwards. We predict **how much** it moves from what the CEO says. Input: the call's transcript
and the stock's daily prices up to the call date. Output: the log volatility of the next 7 trading days,
`y = log std(r_1, ..., r_7)`, where `r_t` are daily log returns and day 1 is the first trading day after the call date.
Metric: RMSE.

Test RMSE (2022–2024 calls; step 6 below writes the full tables to `results/final/FINAL_RESULTS.md`):

| Model | Test RMSE |
|---|---|
| M1 baseline: past 30-day volatility | 0.4972 |
| M2 midterm: linear regression on past volatility + 13 dictionary / structural features | 0.4890 |
| **D1 (final): frozen DistilBERT on the CEO's words + past volatility → neural network** | **0.4586** |
| D2: D1 + the 13 midterm features | 0.4634 |

## 2. Dataset
- **Transcripts:** the public HuggingFace dataset
  [kurry/sp500_earnings_transcripts](https://huggingface.co/datasets/kurry/sp500_earnings_transcripts)
  (33,362 S&P 500 calls; downloaded by step 1 below to `data/raw/hf/`).
- **Prices:** daily adjusted closes from [yfinance](https://pypi.org/project/yfinance/). The cache used for the report
  is in the repository at [data/raw/prices/](data/raw/prices/) (yfinance revises adjusted prices over time).
- **Dictionary:** the Loughran–McDonald master dictionary, downloaded and checksum-verified by
  [src/final/fetch_lm_dictionary.py](src/final/fetch_lm_dictionary.py).
- **Final dataset:** 15,635 calls from 2015–2024 with an identified CEO and complete price windows, built in
  `data/processed/calls.parquet` by the commands below. Splits by year: train 2015–19 (7,192 calls),
  dev 2020–21 (3,329), test 2022–24 (5,114). Unseen-company split: 109 of 546 tickers held out; their 2022–24 calls
  (1,072) form `test_unseen`.
- **Hand-made inputs** ([data/manual/](data/manual/)): `ceo_handcheck.csv`, the 50-call CEO hand check (48 correct);
  `error_sample_ids.txt`, the 100 dev calls inspected in the error analysis.
- Step 1 writes dataset statistics to `results/data_pipeline/`.

## 3. Methods
- **Preprocessing** ([src/data/](src/data/)): split each transcript into prepared remarks and Q&A at the operator's
  first question announcement; find the CEO by searching the introductions for a CEO title next to a speaker's name;
  compute the target and past volatility pv30 (30 trading days before the call).
- **M1** ([src/final/linear_final.py](src/final/linear_final.py)): ŷ = pv30, no training.
- **M2 / M2-L2** (midterm, [src/midterm/linear.py](src/midterm/linear.py)): linear regression on pv30 + 8
  Loughran–McDonald features of the CEO's words + 5 structural features (CEO words and share in each part, number of
  questions); M2-L2 adds L2 regularization tuned on dev.
- **D1 / D2** (final, [src/final/embed.py](src/final/embed.py), [src/final/heads.py](src/final/heads.py)): the CEO's
  prepared remarks and Q&A answers are cut into 512-token chunks, each chunk goes once through a frozen pretrained
  DistilBERT, the chunk vectors are averaged and projected to 128 dimensions, concatenated with pv30 (D1) or with
  pv30 + the 13 midterm features (D2), and fed to a one-hidden-layer MLP that predicts the residual y − pv30.
  Hyperparameters are chosen on dev; 5 seeds are averaged.

## 4. Experiments: how to reproduce every result
Setup (Python 3.11 or 3.12; `requirements.txt` pins the exact package versions used for the results; about 4–5 hours
on an Apple M2 laptop, most of it step 3):
```bash
python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
```
Run every command from the repository root, in this order:

**Step 1 — build the dataset** (~10 min; outputs in `data/` and `results/data_pipeline/`):
```bash
python -c "from huggingface_hub import snapshot_download; snapshot_download('kurry/sp500_earnings_transcripts', repo_type='dataset', local_dir='data/raw/hf')"
python -m src.data.load_transcripts
python -m src.data.speakers --ceo-finder fixed
python -m src.data.targets
python -m src.data.build_calls
python -m src.final.fetch_lm_dictionary
python -m src.midterm.lm_features
python -m src.final.download_assets
```
(`python -m src.data.prices` re-downloads prices; skip it to use the cache in the repository.)

**Step 2 — midterm models M1, M2, M2-L2** on the time and unseen-company splits (<1 min):
```bash
python -m src.final.linear_final
```
→ `results/final/linear/` (includes the dev RMSE of every L2 strength).

**Step 3 — DistilBERT chunk vectors** (~3 h on an M2, resumable):
```bash
python -m src.final.embed
```
→ `data/processed/embeddings/ceo/`.

**Step 4 — D1 and D2:** dev hyperparameter grids, 5 seeds each, test results (30–60 min on CPU):
```bash
python -m src.final.heads --exp main
```
→ `results/final/neural/time/` (`*__grid.csv`: dev grid; `*__best.json`: chosen configuration).

**Step 5 — prepared-remarks vs Q&A ablation** of the final model, and the **unseen-company** experiment (a few min):
```bash
python -m src.final.heads --exp ablations
python -m src.final.heads --exp company
```

**Step 6 — error analysis and the results tables:**
```bash
python -m src.final.error_analysis_final
python -m src.final.tables
```
→ `results/final/error_analysis/` (by day-1 move, by time of day of the call, the 100-call dev sample) and
`results/final/FINAL_RESULTS.md` (every table, with 95% paired bootstrap intervals).

Results are deterministic on the same machine (all seeds fixed).
