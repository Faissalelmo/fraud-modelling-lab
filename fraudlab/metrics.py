import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


def costs(y, amount, alert, review_cost):
    """A missed fraud costs its amount; every alert costs one review. A caught fraud costs only the review."""
    y, alert = np.asarray(y, bool), np.asarray(alert, bool)
    return float(np.asarray(amount)[y & ~alert].sum() + review_cost * alert.sum())


def decision(y, amount, alert, review_cost):
    y, alert = np.asarray(y, bool), np.asarray(alert, bool)
    tp = int((y & alert).sum())
    return {"alerts": int(alert.sum()), "precision": tp / max(1, int(alert.sum())), "recall": tp / int(y.sum()),
            "value_recall": float(np.asarray(amount)[y & alert].sum() / np.asarray(amount)[y].sum()),
            "false_alerts_per_1000": 1000 * float((~y & alert).sum() / (~y).sum()),
            "cost": costs(y, amount, alert, review_cost)}


def ece(y, p, bins=15):
    """Expected calibration error on equal-count bins of the score (ties kept together)."""
    edges = np.unique(np.quantile(p, np.linspace(0, 1, bins + 1)))
    b = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, max(0, len(edges) - 2))
    y = np.asarray(y, float)
    return float(sum((b == i).mean() * abs(y[b == i].mean() - p[b == i].mean()) for i in np.unique(b)))


def ranking(y, p):
    return {"auc_pr": float(average_precision_score(y, p)), "auc_roc": float(roc_auc_score(y, p))}


def calibration(y, p):
    return {"brier": float(brier_score_loss(y, p)), "ece": ece(y, p),
            "expected_frauds": float(np.sum(p)), "actual_frauds": int(np.sum(y))}


def psi(ref, new, bins=10):
    """Population stability index. Missing values are their own bin."""
    ref, new = np.asarray(ref, float), np.asarray(new, float)
    edges = np.unique(np.nanquantile(ref, np.linspace(0, 1, bins + 1)))[1:-1]
    n = len(edges) + 2

    def share(v):
        b = np.where(np.isnan(v), n - 1, np.searchsorted(edges, v, side="right"))
        return np.clip(np.bincount(b, minlength=n) / len(v), 1e-6, None)
    a, b = share(ref), share(new)
    return float(np.sum((b - a) * np.log(b / a)))


def card_bootstrap(cards, y, p_a, p_b, n=300, seed=7):
    """95% interval of AUC-PR(a) - AUC-PR(b), resampling cards (a card's payments are not independent)."""
    rng = np.random.default_rng(seed)
    codes = np.unique(cards, return_inverse=True)[1]
    k = codes.max() + 1
    y = np.asarray(y)
    # Sorting once and using weights makes each draw cheap.
    def prep(p):
        o = np.argsort(-p, kind="stable"); s = p[o]
        last = np.r_[s[1:] != s[:-1], True]
        return codes[o], y[o].astype(float), last
    A, B = prep(np.asarray(p_a)), prep(np.asarray(p_b))

    def ap(prepared, w):
        c, yy, last = prepared
        ww = w[c]
        tp, tot = np.cumsum(ww * yy)[last], np.cumsum(ww)[last]
        prec = tp / np.maximum(tot, 1e-12)
        return float(np.sum(np.diff(np.r_[0, tp]) * prec) / tp[-1])
    a, b = [], []
    for _ in range(n):
        w = np.bincount(rng.integers(0, k, k), minlength=k).astype(float)
        a.append(ap(A, w)); b.append(ap(B, w))
    q = lambda v: [float(x) for x in np.percentile(v, [2.5, 97.5])]
    return {"a_ci": q(a), "b_ci": q(b), "diff_ci": q(np.subtract(a, b))}
