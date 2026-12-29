"""Raw payments -> data/features.parquet (features + label)."""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fraudlab.data import FEATS, connect, features, raw

t0 = time.time()
con = connect()
src = raw(con)
con.execute(f"""COPY (SELECT f.*, p.label FROM ({features(con, src)}) f JOIN payments p USING (txn_id) ORDER BY f.t, f.txn_id)
                TO '{FEATS.as_posix()}' (FORMAT parquet)""")
print(con.sql(f"SELECT count(*), sum(label) FROM '{FEATS.as_posix()}'").fetchall(), f"{time.time()-t0:.1f} s")
