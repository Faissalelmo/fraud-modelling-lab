import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score

from fraudlab.config import PERIODS
from fraudlab.data import NUMERIC, connect, features
from fraudlab.metrics import card_bootstrap, costs, psi
from fraudlab.models import undersample, undo_sampling

DAY = 86400
T0 = 1577836800  # 2020-01-01 00:00


def run(rows):
    con = connect()
    d = pd.DataFrame(rows, columns=["txn_id", "t", "card", "merchant", "category", "amount"])
    con.register("p", d)
    return con.sql(features(con, "p")).df().set_index("txn_id").sort_index()


@pytest.fixture
def payments():
    rng = np.random.default_rng(1)
    n = 3000
    return pd.DataFrame({"txn_id": range(n), "t": T0 + np.sort(rng.integers(0, 60 * DAY, n)), "card": rng.integers(0, 8, n).astype(str),
                         "merchant": rng.integers(0, 20, n).astype(str), "category": rng.choice(["a", "b"], n),
                         "amount": rng.gamma(2, 40, n).round(2)})


def test_no_feature_reads_the_future(payments):
    """Change everything after day 30: features up to day 30 must not move."""
    cut = T0 + 30 * DAY
    changed = payments.copy()
    later = changed.t > cut
    changed.loc[later, "amount"] = 99999.0
    changed.loc[later, "category"] = "a"
    a, b = run(payments.values.tolist()), run(changed.values.tolist())
    keep = a.t <= cut
    assert keep.sum() > 1000
    pd.testing.assert_frame_equal(a[keep], b[keep])
    assert not a[~keep][NUMERIC].equals(b[~keep][NUMERIC])


def test_a_payment_does_not_count_itself_or_the_same_second():
    f = run([[1, T0, "c", "m", "a", 10.0], [2, T0, "c", "m", "a", 20.0], [3, T0 + 60, "c", "m", "a", 30.0]])
    assert f.card_n_1h.tolist() == [0, 0, 2]
    assert f.card_avg_30d.isna().tolist() == [True, True, False]
    assert f.card_avg_30d[3] == 15 and f.amount_vs_card[3] == 2 and f.secs_since_prev[3] == 60


def test_window_limits():
    f = run([[1, T0, "c", "m", "a", 10.0], [2, T0 + DAY, "c", "m", "a", 10.0], [3, T0 + 2 * DAY + 1, "c", "m", "a", 10.0]])
    assert f.card_n_24h.tolist() == [0, 1, 0]


def test_hour_weekday_night():
    f = run([[1, T0 + 22 * 3600, "c", "m", "a", 1.0], [2, T0 + DAY + 4 * 3600, "c", "m", "a", 1.0]])
    assert f.hour.tolist() == [22, 4] and f.night.tolist() == [1, 0]
    assert f.weekday.tolist() == [2, 3]  # 1 January 2020 was a Wednesday


def test_periods_never_overlap_and_leave_a_week():
    p = [tuple(map(pd.Timestamp, PERIODS[k])) for k in ("train", "valid", "calib", "test")]
    assert all((b[0] - a[1]).days >= 7 for a, b in zip(p, p[1:]))


def test_costs():
    y, amount = [1, 1, 0, 0], np.array([100.0, 40.0, 5.0, 5.0])
    assert costs(y, amount, [1, 0, 1, 0], 5) == 40 + 2 * 5
    assert costs(y, amount, [0, 0, 0, 0], 5) == 140


def test_undersampling_keeps_frauds_and_is_undone():
    y = np.r_[np.ones(50), np.zeros(100000)]
    k = undersample(y, 0.1)
    assert k[:50].all() and abs(k[50:].mean() - 0.1) < 0.01
    p = 0.01  # true rate -> what a model sees after sampling -> back
    assert undo_sampling(p / (p + 0.1 * (1 - p)), 0.1) == pytest.approx(p)


def test_psi():
    rng = np.random.default_rng(0); a = rng.normal(size=20000)
    assert psi(a, rng.normal(size=20000)) < 0.01
    assert psi(a, rng.normal(1, 1, 20000)) > 0.5
    assert psi(a, np.where(rng.random(20000) < 0.3, np.nan, a)) > 0.25


def test_bootstrap_agrees_with_sklearn():
    rng = np.random.default_rng(0); y = rng.random(4000) < 0.1
    good, bad = y + rng.normal(0, 0.5, 4000), y + rng.normal(0, 3, 4000)
    b = card_bootstrap(np.arange(4000), y, good, bad, n=200)
    assert b["a_ci"][0] < average_precision_score(y, good) < b["a_ci"][1]
    assert b["diff_ci"][0] > 0
