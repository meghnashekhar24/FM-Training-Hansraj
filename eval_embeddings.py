"""Score embedding sets on the same customers and the same folds, with paired comparisons.
usage: python eval_embeddings.py baseline=/path/a.parquet new=/path/b.parquet
"""
import math, sys
from datetime import date
import lightgbm as lgb
import numpy as np, pandas as pd, polars as pl
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

RAW = "/home/hansraj.singh/project/raw"
CUT, END = date(2027, 10, 1), date(2028, 10, 1)
TARGETS = {"default90": 90, "early30": 30}   # days past due that counts as the event
REPEATS, N_BOOT = 5, 1000


def load_embeddings(specs):
    out = {}
    for item in specs:
        name, path = item.split("=", 1)
        e = pd.read_parquet(path)
        e["user_id"] = e["user_id"].astype(str)
        out[name] = e.set_index("user_id")["embedding"]
    users = sorted(set.intersection(*[set(s.index) for s in out.values()]))
    return {n: np.stack(s.loc[users].to_numpy()).astype("float32") for n, s in out.items()}, users


def target_sets(threshold):
    d = (pl.scan_parquet(f"{RAW}/product_snapshot/**/*.parquet")
         .select("customer_id", "snapshot_date", "days_delinquent")
         .filter(pl.col("days_delinquent") >= threshold))
    cid = pl.col("customer_id").cast(pl.Utf8)
    in_window = set(d.filter((pl.col("snapshot_date") >= CUT) & (pl.col("snapshot_date") < END))
                    .select(cid).unique().collect()["customer_id"])
    before = set(d.filter(pl.col("snapshot_date") < CUT).select(cid).unique().collect()["customer_id"])
    return in_window, before


def make_model(kind, y_train):
    if kind == "LR":
        return make_pipeline(StandardScaler(), LogisticRegressionCV(
            Cs=[0.001, 0.003, 0.01, 0.03, 0.1], cv=3, scoring="roc_auc",
            class_weight="balanced", max_iter=3000))
    spw = (y_train == 0).sum() / max((y_train == 1).sum(), 1)
    return lgb.LGBMClassifier(n_estimators=150, learning_rate=0.03, num_leaves=4,
                              min_child_samples=40, subsample=0.7, subsample_freq=1,
                              colsample_bytree=0.3, reg_lambda=10.0, scale_pos_weight=spw,
                              random_state=0, verbose=-1)


def oof_scores(X, y, kind):
    """Every customer is scored by models that never saw them; averaged over the repeats."""
    s = np.zeros(len(y))
    for tr, te in RepeatedStratifiedKFold(n_splits=5, n_repeats=REPEATS, random_state=0).split(X, y):
        s[te] += make_model(kind, y[tr]).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return s / REPEATS


def metrics(y, s):
    k = max(1, math.ceil(0.05 * len(y)))
    return np.array([roc_auc_score(y, s), average_precision_score(y, s),
                     y[np.argsort(-s)[:k]].sum() / max(y.sum(), 1)])


def bootstrap(y, scores):
    rng = np.random.default_rng(0)
    res = {n: [] for n in scores}
    for _ in range(N_BOOT):
        i = rng.integers(0, len(y), len(y))
        if y[i].sum() == 0:
            continue
        for n, s in scores.items():
            res[n].append(metrics(y[i], s[i]))
    return {n: np.array(v) for n, v in res.items()}


def main():
    embs, users = load_embeddings(sys.argv[1:])
    names = list(embs); base = names[0]
    for tname, thr in TARGETS.items():
        in_window, before = target_sets(thr)
        keep = np.array([u not in before for u in users])
        y = np.array([u in in_window for u in users])[keep].astype(int)
        print(f"\n=== {tname} ({thr}+ days past due): {keep.sum()} customers, "
              f"{y.sum()} positives ({y.mean():.2%}) ===")
        for kind in ("LR", "GBDT"):
            scores = {n: oof_scores(embs[n][keep], y, kind) for n in names}
            boot = bootstrap(y, scores)
            rows = []
            for n in names:
                lo, hi = np.percentile(boot[n], [2.5, 97.5], axis=0)
                rows.append([n] + [f"{a:.3f} [{l:.3f}-{h:.3f}]"
                                   for a, l, h in zip(metrics(y, scores[n]), lo, hi)])
            print(f"\n{kind}")
            print(pd.DataFrame(rows, columns=["embedding", "ROC-AUC", "PR-AUC", "recall@5%"]).to_string(index=False))
            for n in names[1:]:
                d = boot[n] - boot[base]
                lo, hi = np.percentile(d[:, 0], [2.5, 97.5])
                print(f"  {n} minus {base}: ROC-AUC {d[:, 0].mean():+.3f} [{lo:+.3f}, {hi:+.3f}], "
                      f"better in {(d[:, 0] > 0).mean():.0%} of resamples")


if __name__ == "__main__":
    main()
