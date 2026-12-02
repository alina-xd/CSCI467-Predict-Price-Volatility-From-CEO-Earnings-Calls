"""Final report, midterm models on the final dataset (CPU, under a minute).

  M1         baseline: y_hat = pv30
  M2         midterm method: linear regression on pv30 + 8 dictionary + 5 structural features
  M2-L2      M2 with L2 regularization (strength picked on dev from 0.001, 0.01, ..., 10000)

Each model is fit on train and evaluated on every test part of the time split and the
unseen-company split. Test differences come with paired bootstrap intervals (2,000 resamples)
against M1 and against M2.

Outputs: results/final/linear/<split>/<split>__<model>.json, results/final/predictions/.
Usage: python -m src.final.linear_final
"""
from src.final.data import LM, PV, STRUCT, evaluate, fmt_metrics, load_table, parts
from src.midterm.linear import L2Model, LinearModel

MODELS = {
    "M2_linear": (LinearModel, PV + LM + STRUCT),
    "M2_linear_L2": (L2Model, PV + LM + STRUCT),
}


def main():
    df = load_table()
    for split in ("time", "company"):
        p = parts(df, split)
        tr, dv = p["train"], p["dev"]
        subdir = f"final/linear/{split}"
        m1, _ = evaluate("M1_baseline", split, {k: (d, d.pv30.to_numpy()) for k, d in p.items()},
                         {"model": "M1_baseline", "features": PV}, subdir)
        print(f"[{split}] M1_baseline: {fmt_metrics(m1)}")
        m2_pred = None
        for name, (cls, cols) in MODELS.items():
            model = cls(cols).fit(tr, dv)
            config = {"model": name, "features": cols}
            if hasattr(model, "l2_strength"):
                config.update(l2_strength=model.l2_strength, dev_rmse_by_l2_strength=model.dev_rmse_by_strength)
            metrics, pred = evaluate(name, split, {k: (d, model.predict(d)) for k, d in p.items()}, config, subdir,
                                     ref_preds=m2_pred)
            if name == "M2_linear":
                m2_pred = pred
            print(f"[{split}] {name}: {fmt_metrics(metrics)}")


if __name__ == "__main__":
    main()
