"""Default-in-12-months task on our own embeddings (cut 2027-10-01), 5-fold CV."""
import math
from datetime import date
import numpy as np, pandas as pd, polars as pl, lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score

W = "/opt/dlami/nvme/hansraj.singh"
RAW = "/home/hansraj.singh/project/raw"
CUT, END = date(2027, 10, 1), date(2028, 10, 1)

# ---- labels: 90+ days past due in the 12 months after the cut
d = pl.scan_parquet(f"{RAW}/product_snapshot/**/*.parquet").select(
    "customer_id", "snapshot_date", "days_delinquent")
dq = pl.col("days_delinquent") >= 90
pos = set(d.filter(dq & (pl.col("snapshot_date") >= CUT) & (pl.col("snapshot_date") < END))
          .select("customer_id").unique().collect()["customer_id"].cast(pl.Utf8))
prior = set(d.filter(dq & (pl.col("snapshot_date") < CUT))
            .select("customer_id").unique().collect()["customer_id"].cast(pl.Utf8))

emb = pd.read_parquet(f"{W}/embeddings_cut.parquet")
emb["user_id"] = emb["user_id"].astype(str)
print("customers with embeddings:", len(emb),
      "| ids matching raw customer_id:", len(set(emb.user_id) & (pos | prior)), "(positives or prior-delinquent)")

emb["label"] = emb.user_id.isin(pos).astype(int)
emb["eval_ts"] = pd.Timestamp(CUT)
labels = emb[["user_id", "eval_ts", "label"]]
labels.to_parquet(f"{W}/labels_cut_all.parquet")

task = emb[~emb.user_id.isin(prior)].reset_index(drop=True)   # drop already-delinquent
print(f"dropped already 90+ before cut: {len(emb)-len(task)}")
print(f"task: {len(task)} customers, {int(task.label.sum())} defaulters ({task.label.mean():.2%})")
task[["user_id", "eval_ts", "label"]].to_parquet(f"{W}/labels_cut.parquet")

X = np.stack(task.embedding.to_numpy()).astype("float32")
y = task.label.to_numpy()

# ---- 5-fold CV, out-of-fold scores for each model
def make(name):
    if name == "LR":
        return make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=2000))
    if name == "GBDT":
        return lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=8,
                                  min_child_samples=20, subsample=0.8, subsample_freq=1,
                                  colsample_bytree=0.5, scale_pos_weight=(y == 0).sum() / max((y == 1).sum(), 1),
                                  random_state=0, verbose=-1)
    return make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(128,), alpha=1e-2,
                         early_stopping=True, max_iter=300, random_state=0))

oof = {n: np.zeros(len(y)) for n in ("LR", "GBDT", "MLP")}
for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(X, y):
    for n in oof:
        m = make(n).fit(X[tr], y[tr])
        oof[n][te] = m.predict_proba(X[te])[:, 1]

# ---- metrics with bootstrap 95% ranges
def recall_at(y, s, frac=0.05):
    k = max(1, math.ceil(frac * len(y)))
    return y[np.argsort(-s)[:k]].sum() / max(y.sum(), 1)

def metrics(y, s):
    return roc_auc_score(y, s), average_precision_score(y, s), recall_at(y, s)

rng = np.random.default_rng(0)
rows = []
for n, s in oof.items():
    point = metrics(y, s)
    boots = []
    for _ in range(1000):
        i = rng.integers(0, len(y), len(y))
        if y[i].sum() == 0:
            continue
        boots.append(metrics(y[i], s[i]))
    lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
    rows.append([n] + [f"{p:.3f} [{l:.3f}-{h:.3f}]" for p, l, h in zip(point, lo, hi)])
print(f"\nbaseline PR-AUC (prevalence): {y.mean():.4f}")
print(pd.DataFrame(rows, columns=["model", "ROC-AUC", "PR-AUC", "recall@5%"]).to_string(index=False))
pd.DataFrame({"user_id": task.user_id, "label": y, **oof}).to_parquet(f"{W}/oof_scores_cut.parquet")
