"""Midterm features: Loughran-McDonald word proportions and net tone over all of the
CEO's words in the call (prepared remarks and Q&A answers together), and the
CEO's word count and share of all words, separately for the prepared remarks and the
Q&A, and the number of questions.
Writes data/processed/lm_features.parquet (one row per call_id).

The bundled dictionary is an older LM Master Dictionary release (via the
pysentiment2 package). To use the latest one, download it from
https://sraf.nd.edu/loughranmcdonald-master-dictionary/ and save it over
data/raw/lm/LM_MasterDictionary.csv (same column names).

Usage: python -m src.midterm.lm_features
"""
import re

import pandas as pd

from src.config import CALLS_PATH, LM_DICT_PATH, LM_FEATURES_PATH

CATEGORIES = ["negative", "positive", "uncertainty", "litigious", "constraining", "strong_modal", "weak_modal"]
TOKEN_RE = re.compile(r"[a-z]+(?:'[a-z]+)?")


def load_lexicon() -> dict[str, set[str]]:
    d = pd.read_csv(LM_DICT_PATH)
    d["Word"] = d["Word"].astype(str).str.upper()
    lex = {c: set(d.loc[d[c.capitalize()] > 0, "Word"]) for c in CATEGORIES[:5]}
    modal = d.get("Modal", d.get("Modal Strength"))
    lex["strong_modal"] = set(d.loc[modal == 1, "Word"])
    lex["weak_modal"] = set(d.loc[modal == 3, "Word"])
    return lex


def lm_proportions(text: str, lex) -> dict[str, float]:
    toks = [t.upper() for t in TOKEN_RE.findall((text or "").lower())]
    n = len(toks)
    counts = {c: sum(1 for t in toks if t in lex[c]) for c in CATEGORIES}
    feats = {c: (counts[c] / n if n else 0.0) for c in CATEGORIES}
    pos_neg = counts["positive"] + counts["negative"]
    feats["tone"] = (counts["positive"] - counts["negative"]) / pos_neg if pos_neg else 0.0
    return feats


def main():
    lex = load_lexicon()
    print({k: len(v) for k, v in lex.items()})
    calls = pd.read_parquet(CALLS_PATH, columns=["call_id", "ceo_prepared_text", "ceo_qa_text",
                                                 "ceo_prepared_words", "ceo_qa_words",
                                                 "ceo_prepared_share", "ceo_qa_share", "n_questions"])
    rows = []
    for r in calls.itertuples(index=False):
        text = f"{r.ceo_prepared_text or ''}\n{r.ceo_qa_text or ''}"
        row = {"call_id": r.call_id}
        row.update({f"lm_{k}": v for k, v in lm_proportions(text, lex).items()})
        row["ceo_prepared_words"] = r.ceo_prepared_words
        row["ceo_qa_words"] = r.ceo_qa_words
        row["ceo_prepared_share"] = r.ceo_prepared_share
        row["ceo_qa_share"] = r.ceo_qa_share
        row["n_questions"] = r.n_questions
        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_parquet(LM_FEATURES_PATH, index=False)
    print(out.describe().T[["mean", "std"]].round(4))


if __name__ == "__main__":
    main()
