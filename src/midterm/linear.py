"""Midterm models (all CPU), on the time split (train 2015-19, dev 2020-21, test 2022-24).

  M1        baseline: y_hat = pv30 (no text, no training)
  M2        linear regression on pv30 + Loughran-McDonald + structural features (the proposal's midterm method)
  M2_L2     M2 with L2 regularization, strength picked on dev
  ablations (linear regression with L2 regularization): dictionary only / structural only, each with pv30
  dictionary = 7 Loughran-McDonald proportions + tone over all of the CEO's words
  structural = CEO word count and CEO share of all words, each in the prepared remarks and in the Q&A;
               number of questions
  all_total  (not run here) the earlier 12-feature set, with the CEO's total word count and total
             word share instead of the prepared / Q&A split; the submitted report's error
             analysis used it (python -m src.midterm.error_analysis --features all_total)

Models are fit on train, hyperparameters are picked on dev, and test is reported once.
Outputs: results/midterm/time/time__<model>.json, summary.csv, summary.md.

Usage: python -m src.midterm.linear
"""
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge as L2Regression
from sklearn.preprocessing import StandardScaler

from src.config import CALLS_PATH, LM_FEATURES_PATH, MIDTERM_RESULTS, RESULTS
from src.eval.metrics import rmse, save_run
from src.midterm.lm_features import CATEGORIES

LM_KEYS = CATEGORIES + ["tone"]
STRUCTURAL = ["ceo_prepared_words", "ceo_qa_words", "ceo_prepared_share", "ceo_qa_share", "n_questions"]
STRUCTURAL_TOTAL = ["ceo_word_count", "ceo_word_share", "n_questions"]
LM = [f"lm_{k}" for k in LM_KEYS]
FEATURE_SETS = {
    "all": ["pv30"] + LM + STRUCTURAL,
    "all_total": ["pv30"] + LM + STRUCTURAL_TOTAL,
    "dictionary": ["pv30"] + LM,
    "structural": ["pv30"] + STRUCTURAL,
}
L2_STRENGTHS = [10.0 ** k for k in range(-3, 5)]  # 0.001, 0.01, ..., 10000
# Standardize features with train mean / sd before fitting. Disabled: the models use raw features.
STANDARDIZE = False
SPLIT = "time"


class Identity:
    """Stand-in for StandardScaler when STANDARDIZE is off."""

    def fit(self, X):
        return self

    def transform(self, X):
        return X.to_numpy()


def make_scaler(X):
    return (StandardScaler() if STANDARDIZE else Identity()).fit(X)


def load():
    calls = pd.read_parquet(CALLS_PATH, columns=["call_id", "y", "pv30", "split_time",
                                               "ceo_word_count", "ceo_word_share"])
    return calls.merge(pd.read_parquet(LM_FEATURES_PATH), on="call_id")


class LinearModel:
    """(Optional standardization) -> linear regression (no regularization)."""

    def __init__(self, cols):
        self.cols = cols

    def fit(self, tr, dv=None):
        self.scaler = make_scaler(tr[self.cols])
        self.model = LinearRegression().fit(self.scaler.transform(tr[self.cols]), tr.y)
        return self

    def predict(self, d):
        return self.model.predict(self.scaler.transform(d[self.cols]))


class L2Model:
    """(Optional standardization) -> linear regression with L2 regularization, strength picked on dev."""

    def __init__(self, cols):
        self.cols = cols

    def fit(self, tr, dv):
        self.scaler = make_scaler(tr[self.cols])
        Xtr, Xdv = self.scaler.transform(tr[self.cols]), self.scaler.transform(dv[self.cols])
        scores = {a: rmse(dv.y, L2Regression(alpha=a).fit(Xtr, tr.y).predict(Xdv)) for a in L2_STRENGTHS}
        self.dev_rmse_by_strength = {f"{a:g}": v for a, v in scores.items()}
        self.l2_strength = min(scores, key=scores.get)
        self.model = L2Regression(alpha=self.l2_strength).fit(Xtr, tr.y)
        return self

    def predict(self, d):
        return self.model.predict(self.scaler.transform(d[self.cols]))


def run(df):
    parts = {p: df[df.split_time == p] for p in ("train", "dev", "test")}
    tr, dv = parts["train"], parts["dev"]
    out_dir = MIDTERM_RESULTS / SPLIT
    out_dir.mkdir(parents=True, exist_ok=True)

    models = {
        "M1_baseline": None,
        "M2_linear": LinearModel(FEATURE_SETS["all"]),
        "M2_linear_L2": L2Model(FEATURE_SETS["all"]),
        **{f"ABL_L2_{k}": L2Model(FEATURE_SETS[k]) for k in ("dictionary", "structural")},
    }
    table = []
    for name, model in models.items():
        if model is not None:
            model.fit(tr, dv)
        metrics = {}
        for part, d in parts.items():
            p = d.pv30.to_numpy() if model is None else model.predict(d)
            metrics[part] = {"rmse": rmse(d.y, p), "n": int(len(d))}
        config = {"model": name, "split": SPLIT, "features": getattr(model, "cols", ["pv30"])}
        if hasattr(model, "l2_strength"):
            config["l2_strength"] = float(model.l2_strength)
            config["dev_rmse_by_l2_strength"] = model.dev_rmse_by_strength
        save_run(f"{SPLIT}__{name}", config, metrics, subdir=str(out_dir.relative_to(RESULTS)))
        table.append({"model": name, **{f"{p}_rmse": m["rmse"] for p, m in metrics.items()}})
        print(f"{name}: " + ", ".join(f"{p}={m['rmse']:.4f}" for p, m in metrics.items()))

    tab = pd.DataFrame(table)
    tab.to_csv(out_dir / "summary.csv", index=False)
    (out_dir / "summary.md").write_text(tab.to_markdown(index=False, floatfmt=".4f"))
    return tab


def main():
    df = load()
    print(f"{len(df)} calls")
    print(run(df).to_string(index=False))


if __name__ == "__main__":
    main()
