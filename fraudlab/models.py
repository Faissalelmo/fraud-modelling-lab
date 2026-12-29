"""The three contenders: hand-written rules, logistic regression, XGBoost."""
import numpy as np
import xgboost as xgb
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from .config import DEVICE, SEED


def period(df, start, end):
    return df[(df.ts >= start) & (df.ts < end)]


def slog(x):
    return np.sign(x) * np.log1p(np.abs(x))


def logistic():
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True), FunctionTransformer(slog),
                         StandardScaler(), LogisticRegression(max_iter=300))


def fit_xgb(x, y, xv=None, yv=None, rounds=600, **params):
    base = dict(objective="binary:logistic", tree_method="hist", eval_metric="aucpr", max_bin=256,
                nthread=6, seed=SEED, device=DEVICE)
    d = xgb.QuantileDMatrix(x, y)
    evals, kw = [], {}
    if xv is not None:
        evals = [(xgb.QuantileDMatrix(xv, yv, ref=d), "valid")]
        kw = dict(early_stopping_rounds=40)
    return xgb.train(base | params, d, rounds, evals=evals, verbose_eval=False, **kw)


def predict(model, x):
    it = getattr(model, "best_iteration", None)
    return model.inplace_predict(x, iteration_range=(0, it + 1) if it is not None else (0, 0))


# Rules an analyst could write after looking at the training period only. Limits are chosen on validation.
def rules(df, night_amount, day_amount, ratio):
    a = df["amount"].to_numpy()
    r = df["amount_vs_card_cat"].fillna(99).to_numpy()
    night = df["night"].to_numpy() == 1
    return (night & (a > night_amount) & (r > ratio)) | (a > day_amount)


def undersample(y, share, seed=SEED):
    """Keep every fraud and a share of the genuine payments."""
    rng = np.random.default_rng(seed)
    return np.asarray(y, bool) | (rng.random(len(y)) < share)


def undo_sampling(p, share):
    """Bring a probability learned on undersampled data back to the true fraud rate."""
    return p * share / (p * share + 1 - p)
