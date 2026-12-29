"""Load the raw payments and build the features with DuckDB."""
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "sparkov.parquet"
FEATS = ROOT / "data" / "features.parquet"
SQL = (ROOT / "sql" / "features.sql").read_text(encoding="utf-8")

NUMERIC = [
    "amount", "hour", "weekday", "night", "card_n_1h", "card_n_24h", "card_sum_24h", "card_max_24h", "card_n_7d",
    "card_n_30d", "card_avg_30d", "card_night_share_30d", "secs_since_prev", "card_cat_n_30d", "card_cat_avg_30d",
    "amount_vs_card", "amount_vs_card_cat", "card_merchant_n_90d", "merchant_n_24h", "merchant_avg_7d",
]


def connect():
    con = duckdb.connect()
    con.execute("SET memory_limit='1500MB'; SET threads=6; SET preserve_insertion_order=false")
    con.execute("CREATE MACRO div(a, b) AS a // b")  # BigQuery's DIV, so both engines run the same file
    return con


def raw(con) -> str:
    """Register the raw table under the names the feature query expects."""
    con.execute(f"""CREATE OR REPLACE TEMP TABLE payments AS
        SELECT txn_id, CAST(floor(epoch(ts)) AS BIGINT) AS t, account AS card, counterparty AS merchant,
               category, amount, label FROM '{RAW.as_posix()}'""")
    return "payments"


def features(con, src: str) -> str:
    return SQL.replace("{src}", src)


def load(path=FEATS) -> pd.DataFrame:
    df = pd.read_parquet(path)
    df["ts"] = pd.to_datetime(df["t"], unit="s")
    return df


def matrix(df: pd.DataFrame, categories: list[str]) -> pd.DataFrame:
    """Numeric features plus one column per category, float32."""
    x = df[NUMERIC].astype("float32").copy()
    for c in categories:
        x[f"cat_{c}"] = (df["category"] == c).to_numpy(np.float32)
    return x
