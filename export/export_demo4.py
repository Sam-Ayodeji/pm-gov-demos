"""docs/data/hydraulic.json — the four blocked-split forests, their test cycles, results.

The forests are refitted here with the codebook's own functions and seed; the script stops
if the refit does not reproduce results.json exactly.
"""
import argparse, json, os
import numpy as np, pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from common import f32, u16, write
import demo4_hydraulic_uci as d4

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True); ap.add_argument("--data", required=True)
ap.add_argument("--cache", default="features.pkl")
a = ap.parse_args()
if os.path.exists(a.cache):
    X = pd.read_pickle(a.cache)
else:
    X = d4.build_feature_matrix(a.data).replace([np.inf, -np.inf], np.nan); X.to_pickle(a.cache)
prof = d4.load_profile(a.data).astype(int)
res = {r["target"]: r for r in json.load(open(f"{a.run}/results.json"))["results"]}
n = len(X); tr, te = d4.blocked_split(n)


def flatten(rf):
    roots, feat, thr, right, leaf = [], [], [], [], []
    for est in rf.estimators_:
        t = est.tree_; root = len(feat); roots.append(root)
        order, pos, stack = [], {}, [0]
        while stack:                      # pre-order, so a left child is always next
            i = stack.pop(); pos[i] = len(order); order.append(i)
            if t.children_left[i] != -1:
                stack.append(t.children_right[i]); stack.append(t.children_left[i])
        for i in order:
            if t.children_left[i] == -1:
                feat.append(65535); thr.append(0.0); right.append(0)
                v = t.value[i][0]; leaf.extend(np.rint(v / v.sum() * 65535).astype(int))
            else:
                # sklearn compares float32(x) <= float64 threshold; round the stored
                # float32 threshold DOWN so the comparison cannot flip.
                h = np.float32(t.threshold[i])
                if h > t.threshold[i]:
                    h = np.nextafter(h, np.float32(-np.inf))
                feat.append(int(t.feature[i])); thr.append(h)
                right.append(pos[t.children_right[i]])
    return {"roots": roots, "feature": u16(feat), "threshold": f32(thr), "right": u16(right),
            "leaf": u16(leaf), "nodes": len(feat)}


out, used = {}, set()
models = {}
for name, spec in d4.TARGETS.items():
    if name == "stable_flag":
        continue
    y = prof[:, spec["column"]]; classes = sorted(np.unique(y).tolist()); r = res[name]
    itr, ite = (tr, te) if r["split_is_defensible"] else train_test_split(
        np.arange(n), test_size=.25, random_state=d4.RANDOM_SEED, stratify=y)
    clf = d4.make_pipeline(); clf.fit(X.iloc[itr], y[itr]); p = clf.predict(X.iloc[ite])
    assert abs(accuracy_score(y[ite], p) - r["accuracy"]) < 1e-12, name
    assert confusion_matrix(y[ite], p, labels=classes).tolist() == r["confusion_matrix"], name
    rnd = None
    if r["split_is_defensible"]:
        a1, b1 = train_test_split(np.arange(n), test_size=.25, random_state=d4.RANDOM_SEED, stratify=y)
        c2 = d4.make_pipeline(); c2.fit(X.iloc[a1], y[a1])
        rnd = confusion_matrix(y[b1], c2.predict(X.iloc[b1]), labels=classes).tolist()
    models[name] = clf
    out[name] = {"tier": spec["tier"], "classes": classes,
                 "labels": [spec["labels"][c] for c in classes],
                 "defensible": r["split_is_defensible"], "accuracy": r["accuracy"],
                 "worst_class_recall": r["worst_class_recall"], "macro_f1": r["macro_f1"],
                 "random": r["random_split_reference"], "premium": r["leakage_premium_accuracy"],
                 "confusion": r["confusion_matrix"], "confusion_random": rnd,
                 "per_class": r["per_class"], "top": list(r["top_features"].items())[:8],
                 "impute": clf.named_steps["impute"].statistics_.tolist(),
                 "forest": {"classes": classes, **flatten(clf.named_steps["rf"])}}
    print(name, out[name]["forest"]["nodes"], "nodes; accuracy", round(r["accuracy"], 4))

# Test cycles of the BLOCKED split only: these rows are unseen by the blocked models.
rows = te
probs = {k: np.round(models[k].predict_proba(X.iloc[rows]), 5).tolist() for k in models
         if out[k]["defensible"]}
write("hydraulic.json", {
    "features": list(X.columns), "sensors": d4.SENSOR_RATES,
    "cycles": rows.tolist(), "n_cycles": n, "train_end": int(tr[-1]), "test_start": int(te[0]),
    "x": f32(X.iloc[rows].to_numpy()),
    "profile": prof[rows][:, :4].tolist(), "profile_all": prof[:, :4].tolist(),
    "targets": out, "python_proba": probs,
})
