"""Choose features, sampling, hyperparameters and rule limits on the validation period. Never reads the test."""
import itertools, json, os, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR", "false")
import mlflow
import numpy as np
from fraudlab.config import PERIODS, REVIEW_COST, SEED
from fraudlab.data import ROOT, load, matrix
from fraudlab.metrics import costs, ranking
from fraudlab.models import fit_xgb, logistic, period, predict, rules, undersample

mlflow.set_tracking_uri(f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")
mlflow.set_experiment("fraud-tuning")
df = load()
tr, va = period(df, *PERIODS["train"]), period(df, *PERIODS["valid"])
del df
cats = sorted(tr.category.unique())
xt, yt, xv, yv = matrix(tr, cats), tr.label.to_numpy(), matrix(va, cats), va.label.to_numpy()
runs = []


def trial(name, group, x=xt, y=yt, xval=xv, **p):
    t0 = time.time()
    m = fit_xgb(x, y, xval, yv, **p)
    s = {**ranking(yv, predict(m, xval)), "trees": m.best_iteration + 1, "seconds": round(time.time() - t0, 1)}
    with mlflow.start_run(run_name=name):
        mlflow.set_tag("group", group); mlflow.log_params(p | {"rows": len(y)}); mlflow.log_metrics(s)
    runs.append({"name": name, "group": group, "params": p, "rows": len(y), **s})
    print(name, p, {k: round(v, 4) for k, v in s.items()}, flush=True)
    return s["auc_pr"]


start = dict(max_depth=6, learning_rate=0.1, min_child_weight=5, subsample=0.8, colsample_bytree=0.8)
trial("all features, all rows", "reference", **start)
# 1. Are the history features worth it?
simple = [c for c in xt.columns if c in ("amount", "hour", "weekday", "night") or c.startswith("cat_")]
trial("payment only, no history", "features", x=xt[simple], xval=xv[simple], **start)
# 2. Sampling and class weights
for share in (0.3, 0.1, 0.03):
    k = undersample(yt, share)
    trial(f"keep {share:.0%} of genuine payments", "sampling", x=xt[k], y=yt[k], **start)
trial("class weight", "sampling", scale_pos_weight=float((yt == 0).sum() / yt.sum()), **start)
# 3. Random search
rng = np.random.default_rng(SEED)
space = dict(max_depth=[4, 6, 8, 10], learning_rate=[0.05, 0.1, 0.2], min_child_weight=[1, 5, 20],
             subsample=[0.7, 0.9], colsample_bytree=[0.5, 0.8], reg_lambda=[1.0, 10.0])
for i in range(12):
    trial(f"search {i + 1}", "search", **{k: v[int(rng.integers(len(v)))] for k, v in space.items()})

best = max((r for r in runs if r["group"] in ("reference", "search")), key=lambda r: r["auc_pr"])
lr = logistic().fit(xt, yt)
lr_score = ranking(yv, lr.predict_proba(xv)[:, 1])
grid = [{"night_amount": a, "day_amount": b, "ratio": r} for a, b, r in
        itertools.product([100, 200, 250, 300, 500], [500, 700, 900, 1200, 2000], [1, 2, 3, 5])]
rule = min(grid, key=lambda g: costs(yv, va.amount, rules(va, **g), REVIEW_COST))
out = {"rows": {"train": len(tr), "valid": len(va)}, "frauds": {"train": int(yt.sum()), "valid": int(yv.sum())},
       "runs": runs, "best": {"params": best["params"], "trees": best["trees"], "auc_pr": best["auc_pr"]},
       "logistic": lr_score, "rules": rule}
(ROOT / "reports" / "tuning.json").write_text(json.dumps(out, indent=2))
print("best", out["best"], "\nlogistic", lr_score, "\nrules", rule)
