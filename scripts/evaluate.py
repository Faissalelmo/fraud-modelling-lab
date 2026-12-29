"""Final model: calibrate, set the decision rule, then read the test period once. Writes reports/test.json."""
import json, os, sys, time, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore", message=".*mismatched devices.*")
import mlflow
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.cluster import KMeans
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler
from fraudlab.config import ACCEPTANCE, PERIODS, REVIEW_COST, REVIEW_COSTS, SEED
from fraudlab.data import NUMERIC, ROOT, connect, features, load, matrix, raw
from fraudlab.metrics import calibration, card_bootstrap, costs, decision, psi, ranking
from fraudlab.models import fit_xgb, logistic, period, predict, rules

tuning = json.loads((ROOT / "reports" / "tuning.json").read_text())
params, trees = tuning["best"]["params"], tuning["best"]["trees"]
df = load()
P = {k: period(df, *v) for k, v in PERIODS.items()}
del df
cats = sorted(P["train"].category.unique())
X = {k: matrix(v, cats) for k, v in P.items()}
Y = {k: v.label.to_numpy() for k, v in P.items()}
te = P["test"]
out = {"periods": {k: {"from": PERIODS[k][0], "to": PERIODS[k][1], "payments": len(v), "frauds": int(Y[k].sum())}
                   for k, v in P.items()}, "params": params, "trees": trees, "review_cost": REVIEW_COST}

# 1. Models
t0 = time.time()
model = fit_xgb(X["train"], Y["train"], rounds=trees, **params)
out["train_seconds"] = round(time.time() - t0, 1)
lr = logistic().fit(X["train"], Y["train"])
raw_p = {k: predict(model, X[k]).astype(float) for k in ("calib", "test")}
lr_p = {k: lr.predict_proba(X[k])[:, 1] for k in ("calib", "test")}

# 2. Calibration: fitted on the first half of the calibration period, chosen on the second half, refitted on all of it
logit = lambda p: np.log(np.clip(p, 1e-7, 1 - 1e-7) / (1 - np.clip(p, 1e-7, 1 - 1e-7))).reshape(-1, 1)


def calibrator(kind, p, y):
    if kind == "none":
        return lambda q: q
    if kind == "platt":
        m = LogisticRegression(alpha=1e-6).fit(logit(p), y)
        return lambda q: m.predict_proba(logit(q))[:, 1]
    m = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(p, y)
    return m.predict


half = (P["calib"].ts < "2020-07-13").to_numpy()
yc = Y["calib"]


def best_calibrator(p):
    s = {k: calibration(yc[~half], calibrator(k, p[half], yc[half])(p[~half])) for k in ("none", "platt", "isotonic")}
    kind = min(s, key=lambda k: s[k]["brier"])
    return kind, s, calibrator(kind, p, yc)


kind, scores, cal = best_calibrator(raw_p["calib"])
lr_kind, _, lr_cal = best_calibrator(lr_p["calib"])
out["calibration_choice"] = {"xgboost": kind, "logistic": lr_kind, "xgboost_scores": scores}
p = {k: cal(v) for k, v in raw_p.items()}
q = {k: lr_cal(v) for k, v in lr_p.items()}

# 3. Decision: one threshold, or "alert when probability x amount is worth a review"? Chosen on the calibration period
amt = {k: P[k].amount.to_numpy() for k in P}


def threshold(p_, rc):
    grid = np.unique(np.r_[np.geomspace(1e-4, 0.5, 60), np.linspace(0.5, 0.99, 20)])
    return float(min(grid, key=lambda t: costs(yc, amt["calib"], p_ >= t, rc)))


thr = threshold(p["calib"], REVIEW_COST)
lr_thr = threshold(q["calib"], REVIEW_COST)
c_fixed = costs(yc, amt["calib"], p["calib"] >= thr, REVIEW_COST)
c_value = costs(yc, amt["calib"], p["calib"] * amt["calib"] > REVIEW_COST, REVIEW_COST)
policy = "value" if c_value < c_fixed else "fixed"
out["policy"] = {"chosen": policy, "threshold": thr, "logistic_threshold": lr_thr,
                 "calib_cost_fixed": c_fixed, "calib_cost_value": c_value}


def alerts(prob, amount, rc=REVIEW_COST, t=thr):
    return prob * amount > rc if policy == "value" else prob >= t


# 4. The test period
y, a = Y["test"], amt["test"]
A = {"no_control": np.zeros(len(y), bool), "rules": rules(te, **tuning["rules"]),
     "logistic": alerts(q["test"], a, t=lr_thr), "xgboost": alerts(p["test"], a)}
out["test"] = {k: decision(y, a, v, REVIEW_COST) for k, v in A.items()}
out["test"]["xgboost"] |= ranking(y, raw_p["test"]) | calibration(y, p["test"])
out["test"]["logistic"] |= ranking(y, lr_p["test"]) | calibration(y, q["test"])
out["test"]["xgboost"]["uncalibrated"] = calibration(y, raw_p["test"])
out["test"]["fraud_amount"] = float(a[y == 1].sum())
out["test"]["xgboost_fixed_threshold"] = decision(y, a, p["test"] >= thr, REVIEW_COST)
out["test"]["xgboost_value_policy"] = decision(y, a, p["test"] * a > REVIEW_COST, REVIEW_COST)
out["bootstrap"] = card_bootstrap(te.card.to_numpy(), y, raw_p["test"], lr_p["test"])
bins = pd.qcut(p["test"][p["test"] > 0.001], 10, duplicates="drop")
g = pd.DataFrame({"p": p["test"][p["test"] > 0.001], "y": y[p["test"] > 0.001], "b": bins}).groupby("b", observed=True)
out["reliability"] = [{"predicted": float(v.p.mean()), "observed": float(v.y.mean()), "n": len(v)} for _, v in g]
out["review_cost_sensitivity"] = []
for rc in REVIEW_COSTS:
    r = {"review_cost": rc, "rules": costs(y, a, A["rules"], rc), "no_control": float(a[y == 1].sum()),
         "logistic": costs(y, a, alerts(q["test"], a, rc, threshold(q["calib"], rc)), rc),
         "xgboost": costs(y, a, alerts(p["test"], a, rc, threshold(p["calib"], rc)), rc)}
    out["review_cost_sensitivity"].append(r)

# 5. Stability: months, segments, features, unseen cards
month = te.ts.dt.strftime("%Y-%m").to_numpy()
al = A["xgboost"]


def segment(mask):
    return {"payments": int(mask.sum()), "frauds": int(y[mask].sum()), "auc_pr": ranking(y[mask], raw_p["test"][mask])["auc_pr"],
            "expected_frauds": float(p["test"][mask].sum()), "recall": float(al[mask & (y == 1)].mean()),
            "precision": float(y[mask & al].mean()) if (mask & al).any() else None}


out["months"] = {m: segment(month == m) for m in np.unique(month)}
out["categories"] = {c: segment((te.category == c).to_numpy()) for c in cats}
allc = pd.concat([v[["card", "label"]] for v in P.values()]).groupby("card").label.mean()
fraud_only = te.card.isin(allc[allc == 1].index).to_numpy()
first = np.isnan(te.card_avg_30d.to_numpy())
out["fraud_only_cards"] = {"payments": int(fraud_only.sum()), "without_them": segment(~fraud_only)}
out["feature_psi"] = {c: psi(X["train"][c], X["test"][c]) for c in NUMERIC}
out["score_psi"] = psi(predict(model, X["calib"]), raw_p["test"])
fold = lambda d: d.card.map(lambda c: int(c) % 5 == 0).to_numpy()
hold_tr, hold_te = fold(P["train"]), fold(te)
m2 = fit_xgb(X["train"][~hold_tr], Y["train"][~hold_tr], rounds=trees, **params)
seen_like = ranking(y[hold_te], raw_p["test"][hold_te])["auc_pr"]
unseen = ranking(y[hold_te], predict(m2, X["test"][hold_te]).astype(float))["auc_pr"]
out["unseen_cards"] = {"cards": int(te.card[hold_te].nunique()), "frauds": int(y[hold_te].sum()),
                       "auc_pr_cards_in_training": seen_like, "auc_pr_cards_unseen": unseen}

# 6. Fraud types: clusters learned on training frauds, then used to see which type the model misses
def shape(d):
    h = 2 * np.pi * d.hour / 24
    return np.c_[np.log1p(d.amount), np.cos(h), np.sin(h), d.category.str.endswith("_net")]


ft, fe = P["train"][Y["train"] == 1], te[y == 1]
sc = StandardScaler().fit(shape(ft)); Zt, Ze = sc.transform(shape(ft)), sc.transform(shape(fe))
sil = {k: float(silhouette_score(Zt, KMeans(k, n_init=10, random_state=SEED).fit_predict(Zt))) for k in range(2, 9)}
k = max(sil, key=sil.get)
km = KMeans(k, n_init=10, random_state=SEED).fit(Zt)
rng = np.random.default_rng(SEED)
ari = [adjusted_rand_score(km.labels_, KMeans(k, n_init=5, random_state=i).fit(Zt[rng.integers(0, len(Zt), len(Zt))]).predict(Zt))
       for i in range(20)]
lab = km.predict(Ze)
out["fraud_types"] = {"k": k, "silhouette": sil, "stability_ari_min": float(min(ari)), "types": [
    {"train_frauds": int((km.labels_ == i).sum()), "test_frauds": int((lab == i).sum()),
     "median_amount": float(ft.amount[km.labels_ == i].median()), "night_share": float(ft.night[km.labels_ == i].mean()),
     "online_share": float(ft.category[km.labels_ == i].str.endswith("_net").mean()),
     "top_category": ft.category[km.labels_ == i].mode()[0],
     "recall": float(al[y == 1][lab == i].mean())} for i in range(k)]}

# 7. What if fraudsters change their habits? The test frauds are modified, features recomputed, model frozen
out["drift"] = {}
con = connect(); raw(con)
con.execute("DELETE FROM payments WHERE t < epoch(TIMESTAMP '2020-05-25')")
end = "epoch(TIMESTAMP '2020-09-01')"
day_t = "(t // 86400) * 86400 + 10 * 3600 + (hash(txn_id) % 36000)::BIGINT"
for name, tx, ax in [("unchanged", "t", "amount"), ("daytime", day_t, "amount"), ("smaller_amounts", "t", "amount * 0.3"),
                     ("daytime_and_smaller", day_t, "amount * 0.3")]:
    con.execute(f"""CREATE OR REPLACE TEMP TABLE scen AS SELECT txn_id, CASE WHEN label=1 AND t>={end} THEN {tx} ELSE t END AS t,
        card, merchant, category, CASE WHEN label=1 AND t>={end} THEN {ax} ELSE amount END AS amount, label FROM payments""")
    s = con.sql(f"SELECT f.*, p.label FROM ({features(con, 'scen')}) f JOIN scen p USING (txn_id) WHERE f.t >= {end}").df()
    xs, ys = matrix(s, cats), s.label.to_numpy()
    rp = predict(model, xs).astype(float); cp = cal(rp); am = s.amount.to_numpy()
    fp = {c: psi(X["train"][c], xs[c]) for c in NUMERIC}
    out["drift"][name] = ranking(ys, rp) | decision(ys, am, alerts(cp, am), REVIEW_COST) | {
        "fraud_amount": float(am[ys == 1].sum()), "expected_frauds": float(cp.sum()),
        "max_feature_psi": max(fp.values()), "max_psi_feature": max(fp, key=fp.get), "score_psi": psi(raw_p["calib"], rp),
        "alert_rate": float(alerts(cp, am).mean())}
    del s, xs

# 8. Explanations, saved model, speed
sample = X["test"].iloc[np.r_[np.flatnonzero(y == 1), np.random.default_rng(SEED).choice(len(y), 5000, replace=False)]]
contrib = np.abs(model.predict(xgb.DMatrix(sample), pred_contribs=True)[:, :-1]).mean(0)
out["importance"] = dict(sorted(zip(sample.columns, map(float, contrib)), key=lambda t: -t[1])[:12])
path = ROOT / "reports" / "model.json"
model.save_model(path)
again = xgb.Booster(model_file=path)
again.set_param({"device": "cpu"})
out["score_replay_max_diff"] = float(np.abs(again.predict(xgb.DMatrix(X["test"])) - raw_p["test"]).max())
one = X["test"].iloc[:1]; lat = []
for _ in range(300):
    t0 = time.perf_counter(); again.predict(xgb.DMatrix(one)); lat.append(1000 * (time.perf_counter() - t0))
out["scoring_ms_one_payment_p95"] = float(np.percentile(lat, 95))

# 9. Acceptance
t = out["test"]["xgboost"]
got = {"auc_pr_gain_over_logistic_ci_low": out["bootstrap"]["diff_ci"][0], "cost_vs_rules": t["cost"] / out["test"]["rules"]["cost"],
       "expected_over_actual_frauds": t["expected_frauds"] / t["actual_frauds"],
       "worst_month_auc_pr_drop": t["auc_pr"] - min(m["auc_pr"] for m in out["months"].values()),
       "max_feature_psi": max(out["feature_psi"].values()), "unseen_cards_auc_pr_drop": seen_like - unseen,
       "score_replay_max_diff": out["score_replay_max_diff"]}
ok = lambda v, op, lim: v > lim if op == ">" else v < lim if op == "<" else lim[0] <= v <= lim[1]
out["acceptance"] = [{"id": k, "text": ACCEPTANCE[k][2], "value": v, "limit": ACCEPTANCE[k][1],
                      "passed": bool(ok(v, *ACCEPTANCE[k][:2]))} for k, v in got.items()]
(ROOT / "reports" / "test.json").write_text(json.dumps(out, indent=2))
np.savez_compressed(ROOT / "data" / "test_scores.npz", y=y, xgb=raw_p["test"], lr=lr_p["test"])
mlflow.set_tracking_uri(f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"); mlflow.set_experiment("fraud-final")
with mlflow.start_run(run_name="test, read once"):
    mlflow.log_params(params | {"trees": trees, "calibration": kind, "policy": policy})
    mlflow.log_metrics({k: v for k, v in t.items() if isinstance(v, (int, float))})
print(json.dumps({k: out[k] for k in ("test", "policy", "calibration_choice", "bootstrap", "acceptance")}, indent=1))
