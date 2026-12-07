"""Plain-table baseline features per customer, from events before the cut date only.
writes feats_behav.parquet and feats_all.parquet (user_id, embedding) so eval_embeddings.py can score them.
"""
from datetime import datetime, timedelta
import numpy as np, pandas as pd, polars as pl
import pyarrow as pa, pyarrow.compute as pc, pyarrow.parquet as pq

W = "/opt/dlami/nvme/hansraj.singh"
CUT = datetime(2027, 10, 1)
NUM = ["credit_score_internal", "credit_score_bureau", "total_aum"]
FLAGS = ["has_debit", "has_credit", "has_checking", "has_wallet", "has_mortgage", "has_consumer_loan"]

t = pq.read_table(f"{W}/intake_cut/events.parquet", columns=["user_id", "ts", "fields"])
cols = {"user_id": t["user_id"], "ts": t["ts"]}
for k in ["event_type"] + NUM + FLAGS:
    cols[k] = pc.map_lookup(t["fields"], pa.scalar(k), "first")
df = pl.from_arrow(pa.table(cols)).filter(pl.col("ts") < CUT)
print("events before cut:", df.height, "customers:", df["user_id"].n_unique())

d90 = CUT - timedelta(days=90)
d30 = CUT - timedelta(days=30)
typed = df.filter(pl.col("event_type").is_not_null())
types = (typed.group_by("event_type").len().sort("len", descending=True).head(40)["event_type"].to_list())

def counts(frame):
    p = (frame.filter(pl.col("event_type").is_in(types)).group_by("user_id", "event_type").len()
         .to_pandas().pivot(index="user_id", columns="event_type", values="len"))
    return p.reindex(columns=types).fillna(0)

gen = df.group_by("user_id").agg(
    n_events=pl.len(), n_days=pl.col("ts").dt.date().n_unique(),
    last=pl.col("ts").max(), first=pl.col("ts").min(),
    n30=(pl.col("ts") >= d30).sum(), n90=(pl.col("ts") >= d90).sum()).to_pandas().set_index("user_id")
gen["days_since_last"] = (CUT - gen["last"]).dt.total_seconds() / 86400
gen["age_days"] = (CUT - gen["first"]).dt.total_seconds() / 86400
gen = gen[["n_events", "n_days", "n30", "n90", "days_since_last", "age_days"]]

c_all, c_90 = counts(typed), counts(typed.filter(pl.col("ts") >= d90))
users = gen.index
behav = pd.concat([np.log1p(c_all.reindex(users).fillna(0)).add_prefix("all_"),
                   np.log1p(c_90.reindex(users).fillna(0)).add_prefix("d90_"),
                   np.log1p(gen[["n_events", "n_days", "n30", "n90"]]),
                   gen[["days_since_last"]], np.log1p(gen[["age_days"]])], axis=1)

snap = {}
for k in NUM + FLAGS:
    col = pl.col(k)
    val = col.cast(pl.Float64, strict=False) if k in NUM else (
        pl.when(col == "true").then(1.0).when(col == "false").then(0.0).otherwise(None))
    s = (df.filter(col.is_not_null()).sort("ts").group_by("user_id")
         .agg(val.last().alias("v")).to_pandas().set_index("user_id")["v"])
    s = s.reindex(users)
    snap[k + "_missing"] = s.isna().astype(float)
    snap[k] = np.log1p(s.clip(lower=0)).fillna(0) if k == "total_aum" else s.fillna(s.median() if s.notna().any() else 0)
allf = pd.concat([behav, pd.DataFrame(snap)], axis=1)

def save(frame, name):
    arr = frame.fillna(0).to_numpy("float32")
    path = f"{W}/{name}.parquet"
    pq.write_table(pa.table({"user_id": pa.array(frame.index.astype(str)),
                             "embedding": pa.array([r.tolist() for r in arr], type=pa.list_(pa.float32()))}), path)
    print(name, arr.shape, "->", path)

save(behav, "feats_behav")
save(allf, "feats_all")
