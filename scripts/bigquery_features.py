"""Run sql/features.sql in BigQuery and compare every value with the DuckDB result.

Usage: uv run python scripts/bigquery_features.py <project-id>
Works in the free BigQuery sandbox (no billing account); tables there expire after 60 days.
"""
import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
from google.cloud import bigquery
from fraudlab.data import FEATS, NUMERIC, ROOT, connect, features, raw

project = sys.argv[1]
bq = bigquery.Client(project=project)
ds = f"{project}.fraud_lab"
bq.create_dataset(bigquery.Dataset(ds), exists_ok=True)

con = connect()
tmp = ROOT / "data" / "payments_bq.parquet"
con.execute(f"COPY (SELECT * FROM {raw(con)}) TO '{tmp.as_posix()}' (FORMAT parquet)")
t0 = time.time()
with open(tmp, "rb") as f:
    bq.load_table_from_file(f, f"{ds}.payments", job_config=bigquery.LoadJobConfig(
        source_format="PARQUET", write_disposition="WRITE_TRUNCATE")).result()
load_s = time.time() - t0
job = bq.query(f"CREATE OR REPLACE TABLE `{ds}.features` AS {features(con, f'`{ds}.payments`')}",
               job_config=bigquery.QueryJobConfig(use_query_cache=False))
job.result()
query_s = (job.ended - job.started).total_seconds()

# Compare inside DuckDB: pull the BigQuery table back and join on the payment id.
back = ROOT / "data" / "features_bq.parquet"
t0 = time.time()
print(f"load {load_s:.0f} s, query {query_s:.0f} s", flush=True)
rows = bq.list_rows(bq.get_table(f"{ds}.features"))
import pyarrow.parquet as pq
w = None
for batch in rows.to_arrow_iterable():
    w = w or pq.ParquetWriter(back, batch.schema)
    w.write_batch(batch)
w.close()
j = f"'{FEATS.as_posix()}' a JOIN '{back.as_posix()}' b USING (txn_id)"
same = lambda c: (f"count(*) FILTER (NOT ((a.{c} IS NULL AND b.{c} IS NULL) OR "
                  f"coalesce(abs(a.{c}-b.{c}) <= 1e-9*greatest(1,abs(a.{c})), false)))")
bad = con.sql(f"SELECT count(*) AS n, {', '.join(f'{same(c)} AS {c}' for c in NUMERIC)} FROM {j}").df().iloc[0].astype(int)
out = {"rows_compared": int(bad.pop("n")), "features_compared": len(NUMERIC), "different_values": int(bad.sum()),
       "by_feature": {k: int(v) for k, v in bad.items() if v}, "upload_s": round(load_s, 1),
       "query_s": round(query_s, 1), "mb_processed": round(job.total_bytes_processed / 1e6, 1),
       "billing_account": False}
(ROOT / "reports" / "bigquery.json").write_text(json.dumps(out, indent=2))
print(out)
