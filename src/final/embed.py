"""Final method, step 1: frozen DistilBERT embeddings of every 512-token chunk of the
CEO's words, kept per chunk so that the heads (src/final/heads.py) can pool them.

For each call, the CEO's prepared remarks and the CEO's Q&A answers are tokenized
separately and cut into chunks of 510 tokens ([CLS] + 510 + [SEP] = 512), at most
MAX_CHUNKS per part (the first 4,080 tokens of each part; this covers the whole text
for about 90% of the parts). Every chunk is run once through the frozen encoder; two
chunk vectors are saved: the [CLS] vector and the mean of the token vectors.

Chunks are sorted by length before batching (less padding) and processed in shards
that are saved as they finish, so an interrupted run resumes where it stopped.

Outputs, in data/processed/embeddings/ceo/:
  chunks.parquet   one row per chunk: call_id, part (prepared | qa), chunk, n_tokens
  cls.npy, mean.npy   float16 arrays [n_chunks, 768], rows aligned with chunks.parquet
  calls.parquet    call_id and an MD5 of the call's input text (heads.py checks it, so
                   embeddings are never matched to a different version of the text)

Usage: python -m src.final.embed [--limit N] [--batch 32]
Runs on CUDA, Apple MPS or CPU; about 2.5 h on an Apple M2 for all 15,635 calls.
"""
import argparse
import hashlib
import time

import numpy as np
import pandas as pd
import torch

from src.config import CALLS_PATH, MODEL_DIR, MODEL_NAME, PROCESSED

BODY = 510          # tokens per chunk besides [CLS] and [SEP]
MAX_CHUNKS = 8      # per part
SHARD = 4096        # chunks per saved shard
EMB_DIR = PROCESSED / "embeddings"
TEXT = "ceo"


def load_texts():
    calls = pd.read_parquet(CALLS_PATH, columns=["call_id", "ceo_prepared_text", "ceo_qa_text"])
    out = pd.DataFrame({"call_id": calls.call_id, "prepared": calls.ceo_prepared_text.fillna(""),
                        "qa": calls.ceo_qa_text.fillna("")})
    out["md5"] = [hashlib.md5((p + "\x00" + q).encode()).hexdigest() for p, q in zip(out.prepared, out.qa)]
    return out


def make_chunk_table(texts, tokenizer):
    rows, ids = [], []
    for part in ("prepared", "qa"):
        col = texts[part].tolist()
        for i in range(0, len(col), 512):
            enc = tokenizer(col[i:i + 512], add_special_tokens=False, truncation=False, verbose=False)["input_ids"]
            for cid, toks in zip(texts.call_id.iloc[i:i + 512], enc):
                for c, s in enumerate(range(0, max(len(toks), 1), BODY)):
                    if c == MAX_CHUNKS:
                        break
                    piece = toks[s:s + BODY]
                    if not piece:
                        continue
                    rows.append((cid, part, c, len(piece)))
                    ids.append(np.asarray(piece, dtype=np.int32))
    return pd.DataFrame(rows, columns=["call_id", "part", "chunk", "n_tokens"]), ids


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def encode(model, ids, order, cls_id, sep_id, device, batch):
    cls_out = np.zeros((len(order), model.config.hidden_size), dtype=np.float16)
    mean_out = np.zeros_like(cls_out)
    for b in range(0, len(order), batch):
        idx = order[b:b + batch]
        seqs = [np.concatenate([[cls_id], ids[j], [sep_id]]) for j in idx]
        L = max(len(s) for s in seqs)
        x = torch.zeros((len(seqs), L), dtype=torch.long)
        m = torch.zeros((len(seqs), L), dtype=torch.long)
        for k, s in enumerate(seqs):
            x[k, :len(s)] = torch.as_tensor(s)
            m[k, :len(s)] = 1
        h = model(input_ids=x.to(device), attention_mask=m.to(device)).last_hidden_state.float()
        mk = m.to(device).unsqueeze(-1).float()
        cls_out[b:b + len(idx)] = h[:, 0].cpu().numpy()
        mean_out[b:b + len(idx)] = ((h * mk).sum(1) / mk.sum(1)).cpu().numpy()
    return cls_out, mean_out


def main():
    from transformers import AutoModel, AutoTokenizer

    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, help="first N calls only (smoke test)")
    ap.add_argument("--batch", type=int, default=32)
    args = ap.parse_args()

    out = EMB_DIR / TEXT if not args.limit else EMB_DIR / f"{TEXT}_limit{args.limit}"
    shards = out / "shards"
    shards.mkdir(parents=True, exist_ok=True)
    model_path = MODEL_DIR if (MODEL_DIR / "config.json").exists() else MODEL_NAME  # local copy, else the hub
    tok = AutoTokenizer.from_pretrained(model_path)
    texts = load_texts()
    if args.limit:
        texts = texts.head(args.limit)
    meta_path = out / "calls.parquet"
    if meta_path.exists() and not pd.read_parquet(meta_path).equals(texts[["call_id", "md5"]]):
        raise SystemExit(f"{out} holds embeddings of different texts; delete it to re-extract")
    texts[["call_id", "md5"]].to_parquet(meta_path, index=False)

    table, ids = make_chunk_table(texts, tok)
    order = np.argsort(table.n_tokens.to_numpy(), kind="stable")
    print(f"{len(texts)} calls, {len(table)} chunks ({table.n_tokens.sum():,} tokens)", flush=True)

    device = pick_device()
    model = AutoModel.from_pretrained(model_path).to(device).eval()
    t0, done = time.time(), 0
    n_shards = (len(order) + SHARD - 1) // SHARD
    for s in range(n_shards):
        path = shards / f"{s:04d}.npz"
        idx = order[s * SHARD:(s + 1) * SHARD]
        if path.exists():
            continue
        c, m = encode(model, ids, idx, tok.cls_token_id, tok.sep_token_id, device, args.batch)
        np.savez(path, idx=idx, cls=c, mean=m)
        done += len(idx)
        rate = done / (time.time() - t0)
        left = sum(len(order[k * SHARD:(k + 1) * SHARD]) for k in range(s + 1, n_shards))
        print(f"shard {s + 1}/{n_shards}: {rate:.1f} chunks/s, about {left / rate / 60:.0f} min left", flush=True)

    cls_all = np.zeros((len(table), model.config.hidden_size), dtype=np.float16)
    mean_all = np.zeros_like(cls_all)
    for s in range(n_shards):
        z = np.load(shards / f"{s:04d}.npz")
        cls_all[z["idx"]], mean_all[z["idx"]] = z["cls"], z["mean"]
    np.save(out / "cls.npy", cls_all)
    np.save(out / "mean.npy", mean_all)
    table.to_parquet(out / "chunks.parquet", index=False)
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
