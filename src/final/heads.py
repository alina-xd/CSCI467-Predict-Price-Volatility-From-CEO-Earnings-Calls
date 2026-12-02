"""Final method, step 2: a small neural network on the frozen DistilBERT chunk vectors
(from src/final/embed.py) and numeric features.

Two models, which differ only in their numeric inputs:
  D1_bert_pv30        chunk vectors + pv30 (the proposal's final method, with a frozen encoder)
  D2_bert_pv30_dict   chunk vectors + pv30 + the 13 midterm features (8 Loughran-McDonald
                      dictionary features, 5 structural features)

Architecture (both): the call's chunk vectors are layer-normalized and averaged, a linear
layer + GELU projects the average to 128 dimensions, which are concatenated with the
standardized numeric features and fed to an MLP with one hidden layer. The network predicts
the standardized residual (y - pv30 - mu) / sd (mu, sd from train), so an untrained network
starts at "past volatility plus the average shift".

Training: AdamW (learning rate 0.001), batches of 128 calls, mean squared error, early
stopping on dev RMSE (patience 10, at most 100 epochs). Hyperparameters (chunk vector:
[CLS] or token mean; hidden size; dropout; weight decay) are picked on dev with seed 0; the
chosen configuration is trained with 5 seeds, and the model evaluated is the average of the
5 seeds' predictions. The final model is whichever of D1 and D2 has the lower dev RMSE.

Experiments (--exp):
  main       D1 and D2 on the time split (grid + 5 seeds each)
  ablations  the final model with prepared-remarks chunks only and with Q&A-answer chunks only
  company    D1 and D2 on the unseen-company split (configurations from the time split)

Outputs: results/final/neural/<split>/<split>__<model>.json, *__grid.csv (dev grid),
*__best.json (chosen configuration); results/final/predictions/<split>__<model>.parquet.
Usage: python -m src.final.heads --exp main|ablations|company
"""
import argparse
import itertools
import json

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from src.config import FINAL_RESULTS
from src.eval.metrics import rmse
from src.final.data import LM, PV, STRUCT, evaluate, load_pred, load_table, parts, seed_everything
from src.final.embed import EMB_DIR, TEXT, load_texts

MODELS = {"D1_bert_pv30": PV, "D2_bert_pv30_dict": PV + LM + STRUCT}
MAX_CHUNKS = 16           # 8 per part (src/final/embed.py)
SEEDS = [0, 1, 2, 3, 4]
GRID = {"pooling": ["cls", "mean"], "hidden": [64, 256], "dropout": [0.1, 0.3], "weight_decay": [1e-4, 1e-2]}
OUT = FINAL_RESULTS / "neural"
torch.set_num_threads(4)


# ---------------------------------------------------------------- data
def load_chunks(call_ids):
    """Padded chunk tensors aligned with call_ids: vectors per pooling, part ids (0 prepared, 1 Q&A), mask."""
    d = EMB_DIR / TEXT
    meta = pd.read_parquet(d / "calls.parquet")
    current = load_texts()
    check = meta.merge(current[["call_id", "md5"]], on="call_id", suffixes=("", "_now"))
    if len(check) != len(current) or (check.md5 != check.md5_now).any():
        raise SystemExit(f"{d} was extracted from different texts; rerun python -m src.final.embed")
    table = pd.read_parquet(d / "chunks.parquet")
    table["row"] = np.arange(len(table))
    table = table.sort_values(["call_id", "part", "chunk"])
    pos = {c: i for i, c in enumerate(call_ids)}
    n = len(call_ids)
    idx = np.full((n, MAX_CHUNKS), -1, dtype=np.int64)
    part = np.zeros((n, MAX_CHUNKS), dtype=np.int64)
    fill = np.zeros(n, dtype=np.int64)
    for cid, p, r in zip(table.call_id, table.part, table.row):
        i = pos.get(cid)
        if i is None or fill[i] == MAX_CHUNKS:
            continue
        idx[i, fill[i]], part[i, fill[i]] = r, int(p == "qa")
        fill[i] += 1
    vecs = {}
    for pooling in GRID["pooling"]:
        emb = np.load(d / f"{pooling}.npy")
        v = np.zeros((n, MAX_CHUNKS, emb.shape[1]), dtype=np.float16)
        v[idx >= 0] = emb[idx[idx >= 0]]
        vecs[pooling] = torch.from_numpy(v)
    return vecs, torch.from_numpy(part), torch.from_numpy(idx >= 0)


class Data:
    """Everything a network needs, as tensors aligned with the rows of df."""

    def __init__(self, df, split, numeric, chunks=None):
        self.df, self.split, self.numeric = df.reset_index(drop=True), split, numeric
        self.parts = {k: np.flatnonzero(self.df.index.isin(v.index)) for k, v in parts(self.df, split).items()}
        tr = self.df.iloc[self.parts["train"]]
        mu, sd = tr[numeric].mean(), tr[numeric].std()
        self.num = torch.tensor(((self.df[numeric] - mu) / sd).to_numpy(), dtype=torch.float32)
        res = tr.y - tr.pv30
        self.t_mu, self.t_sd = float(res.mean()), float(res.std())
        self.t = torch.tensor(((self.df.y - self.df.pv30 - self.t_mu) / self.t_sd).to_numpy(), dtype=torch.float32)
        self.vecs, self.part_id, self.mask = chunks or load_chunks(self.df.call_id.tolist())

    def to_y(self, rows, t):
        return self.df.pv30.to_numpy()[rows] + self.t_mu + self.t_sd * t

    def frame(self, part):
        return self.df.iloc[self.parts[part]]


# ---------------------------------------------------------------- model
class Head(nn.Module):
    def __init__(self, n_num, d_emb=768, hidden=64, dropout=0.1, d_proj=128, keep_part=None):
        super().__init__()
        self.keep_part = keep_part
        self.norm = nn.LayerNorm(d_emb)
        self.proj = nn.Sequential(nn.Dropout(dropout), nn.Linear(d_emb, d_proj), nn.GELU())
        self.mlp = nn.Sequential(nn.Linear(d_proj + n_num, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, num, vecs, part, mask):
        if self.keep_part is not None:  # ablation: chunks of one part only
            mask = mask & (part == self.keep_part)
        empty = ~mask.any(1)
        mask = mask | empty.unsqueeze(1) & (torch.arange(mask.shape[1]) == 0)  # no chunk: use the padding row
        w = mask.float() / mask.float().sum(1, keepdim=True)
        pooled = (w.unsqueeze(-1) * self.norm(vecs.float())).sum(1)
        return self.mlp(torch.cat([self.proj(pooled), num], 1)).squeeze(-1)


def inputs(data, b, pooling):
    return data.num[b], data.vecs[pooling][b], data.part_id[b], data.mask[b]


def run_model(net, data, rows, pooling):
    net.eval()
    with torch.no_grad():
        return torch.cat([net(*inputs(data, b, pooling)) for b in torch.as_tensor(rows).split(512)]).numpy()


def train(data, cfg, seed, keep_part=None, epochs=100, patience=10, lr=1e-3):
    seed_everything(seed)
    net = Head(data.num.shape[1], hidden=cfg["hidden"], dropout=cfg["dropout"], keep_part=keep_part)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=cfg["weight_decay"])
    tr, dv = torch.as_tensor(data.parts["train"]), data.parts["dev"]
    y_dv = data.df.y.to_numpy()[dv]
    gen = torch.Generator().manual_seed(seed)
    best, best_state, bad, history = np.inf, None, 0, []
    for _ in range(epochs):
        net.train()
        for b in tr[torch.randperm(len(tr), generator=gen)].split(128):
            opt.zero_grad()
            loss = nn.functional.mse_loss(net(*inputs(data, b, cfg["pooling"])), data.t[b])
            loss.backward()
            opt.step()
        dev_rmse = rmse(y_dv, data.to_y(dv, run_model(net, data, dv, cfg["pooling"])))
        history.append(dev_rmse)
        if dev_rmse < best - 1e-5:
            best, best_state, bad = dev_rmse, {k: v.clone() for k, v in net.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(best_state)
    return net, {"best_dev_rmse": best, "epochs_run": len(history), "best_epoch": int(np.argmin(history))}


# ---------------------------------------------------------------- experiments
def grid_search(data, name):
    """Seed-0 grid on dev; saves the table and returns the best configuration."""
    rows = []
    for values in itertools.product(*GRID.values()):
        cfg = dict(zip(GRID, values))
        _, info = train(data, cfg, seed=0)
        rows.append({**cfg, **info})
        print(f"  grid {name} {cfg}: dev={info['best_dev_rmse']:.4f}", flush=True)
    table = pd.DataFrame(rows).sort_values("best_dev_rmse")
    (OUT / data.split).mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT / data.split / f"{data.split}__{name}__grid.csv", index=False)
    best = table.iloc[0]
    cast = {"pooling": str, "hidden": int, "dropout": float, "weight_decay": float}
    return {k: cast[k](best[k]) for k in GRID}


def fit_seeds(data, cfg, name, keep_part=None, ref="M2_linear"):
    """Train with every seed; save each seed's RMSE and evaluate the seed-average model."""
    per_seed, preds = [], []
    for seed in SEEDS:
        net, info = train(data, cfg, seed, keep_part=keep_part)
        p = {k: data.to_y(rows, run_model(net, data, rows, cfg["pooling"])) for k, rows in data.parts.items()}
        per_seed.append({k: rmse(data.frame(k).y, v) for k, v in p.items()} | {"seed": seed, **info})
        preds.append(p)
    avg = {k: (data.frame(k), np.mean([p[k] for p in preds], axis=0)) for k in data.parts}
    seeds = pd.DataFrame(per_seed)
    config = {"model": name, **cfg, "keep_part": keep_part, "numeric": data.numeric, "seeds": SEEDS,
              "per_seed": seeds.to_dict("records"),
              "seed_mean": {k: float(seeds[k].mean()) for k in data.parts},
              "seed_sd": {k: float(seeds[k].std()) for k in data.parts}}
    metrics, _ = evaluate(name, data.split, avg, config, f"final/neural/{data.split}",
                          ref_preds=load_pred(data.split, ref))
    print(f"[{data.split}] {name}: 5-seed average " + ", ".join(f"{k}={m['rmse']:.4f}" for k, m in metrics.items())
          + " | single seeds " + ", ".join(f"{k}={seeds[k].mean():.4f}±{seeds[k].std():.4f}" for k in data.parts),
          flush=True)
    return metrics


def best_config(name):
    return json.loads((OUT / "time" / f"time__{name}__best.json").read_text())


def final_model():
    """The model (D1 or D2) with the lower dev RMSE on the time split."""
    dev = {n: json.loads((OUT / "time" / f"time__{n}.json").read_text())["metrics"]["dev"]["rmse"] for n in MODELS}
    return min(dev, key=dev.get)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True, choices=["main", "ablations", "company"])
    args = ap.parse_args()
    df = load_table()
    chunks = load_chunks(df.call_id.tolist())

    if args.exp == "main":
        for name, numeric in MODELS.items():
            data = Data(df, "time", numeric, chunks)
            cfg = grid_search(data, name)
            (OUT / "time" / f"time__{name}__best.json").write_text(json.dumps(cfg, indent=2))
            fit_seeds(data, cfg, name)
        print("final model (lower dev RMSE):", final_model())

    elif args.exp == "ablations":
        final = final_model()
        data = Data(df, "time", MODELS[final], chunks)
        fit_seeds(data, best_config(final), f"{final}__prepared_only", keep_part=0, ref=final)
        fit_seeds(data, best_config(final), f"{final}__qa_only", keep_part=1, ref=final)

    elif args.exp == "company":
        for name, numeric in MODELS.items():
            fit_seeds(Data(df, "company", numeric, chunks), best_config(name), name)


if __name__ == "__main__":
    main()
