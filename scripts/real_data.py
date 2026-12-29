"""The same method on real payments (ULB, European cards, 2 days of September 2013). Writes reports/real_data.json."""
import json, sys, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore", message=".*mismatched devices.*")
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from fraudlab.config import REVIEW_COST
from fraudlab.data import ROOT
from fraudlab.metrics import calibration, card_bootstrap, costs, decision, ranking
from fraudlab.models import fit_xgb, logistic, predict

d = pd.read_csv(ROOT / "data" / "creditcard.csv").sort_values("Time", kind="stable")
n0 = len(d); d = d.drop_duplicates()
x, y, h = d.drop(columns=["Class", "Time"]).astype("float32"), d.Class.to_numpy(), d.Time.to_numpy() / 3600
tr, va, ca, te = h < 20, (h >= 20) & (h < 26), (h >= 26) & (h < 34), h >= 34   # by time: hours since the first payment
params = json.loads((ROOT / "reports" / "tuning.json").read_text())["best"]["params"]   # not re-tuned on this data
m = fit_xgb(x[tr], y[tr], x[va], y[va], **params)
lr = logistic().fit(x[tr], y[tr])
p, q = predict(m, x).astype(float), lr.predict_proba(x)[:, 1]
lg = lambda v: np.log(np.clip(v, 1e-7, 1 - 1e-7) / (1 - np.clip(v, 1e-7, 1 - 1e-7))).reshape(-1, 1)
amount = d.Amount.to_numpy()
out = {"rows": n0, "exact_duplicates_removed": n0 - len(d), "trees": m.best_iteration + 1,
       "frauds": {k: int(y[v].sum()) for k, v in dict(train=tr, valid=va, calib=ca, test=te).items()}, "test": {}}
for name, s in (("xgboost", p), ("logistic", q)):
    c = LogisticRegression(alpha=1e-6).fit(lg(s[ca]), y[ca]).predict_proba(lg(s))[:, 1]   # Platt: too few frauds for isotonic
    out["test"][name] = ranking(y[te], s[te]) | calibration(y[te], c[te]) | decision(y[te], amount[te], c[te] * amount[te] > REVIEW_COST, REVIEW_COST)
out["no_control_cost"] = float(amount[te][y[te] == 1].sum())
out["bootstrap"] = card_bootstrap(np.arange(te.sum()), y[te], p[te], q[te])   # no card id here: payments are resampled
(ROOT / "reports" / "real_data.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=1))
