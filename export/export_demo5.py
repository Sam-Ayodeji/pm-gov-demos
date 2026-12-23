"""docs/data/quality.json — every fitted score in the degradation study.

Re-runs demo5's own run_study() with a recorder on predict_proba, so the page can move the
threshold and the costs without a server. Stops if the re-run differs from results.json.
"""
import argparse, json
import numpy as np
from common import u16, write
import demo5_data_quality as d5

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True); ap.add_argument("--data", required=True)
a = ap.parse_args()
X, y, df = d5.load(a.data)
rec = []
base = d5.HistGradientBoostingClassifier


class Recorder(base):
    def predict_proba(self, x):
        p = super().predict_proba(x); rec.append(p[:, 1]); return p


d5.HistGradientBoostingClassifier = Recorder
res = d5.run_study(X, y)
want = json.load(open(f"{a.run}/results.json"))["results"]
# The order in which run_study visits its levels.
levels = [("Clean training data", "clean", None, res["baseline"], want["baseline"])]
levels += [(f"Sensor noise, {r['snr_db']} dB SNR", "noise", r["snr_db"], r, w)
           for r, w in zip(res["sensor_noise"], want["sensor_noise"])]
levels += [(("Rows lost at random" if r["regime"] == "random" else "Failure records lost")
            + f", {r['rate']:.0%}", "missing_" + r["regime"], r["rate"], r, w)
           for r, w in zip(res["missing"], want["missing"])]
sweep = [("sweep", "sweep", r["failure_share"], r, w) for r, w in
         zip(res["missing_strength_sweep"], want["missing_strength_sweep"])]
levels += sweep
levels += [(("Random label flips" if r["mode"] == "flip" else "Failure labels on the wrong record")
            + f", {r['failure_label_rate']:.0%}", "label_" + r["mode"], r["failure_label_rate"], r, w)
           for r, w in zip(res["label_noise"], want["label_noise"])]
levels += [(f"All three defects, level {r['composite']}", "combined", r["composite"], r, w)
           for r, w in zip(res["combined"], want["combined"])]
S = d5.N_SEEDS
assert len(rec) == 2 * S * len(levels), (len(rec), len(levels))
EPS = 1e-6


def q(p):                                    # logit scale: thresholds here are ~0.004
    p = np.clip(p, EPS, 1 - EPS); z = np.log(p / (1 - p)); m = np.log((1 - EPS) / EPS)
    return np.rint((z + m) / (2 * m) * 65535)


ys = [d5.make_splits(X, y, d5.RANDOM_SEED + i) for i in range(S)]
out = []
for k, (name, kind, value, r, w) in enumerate(levels):
    for key in ("recall", "precision", "pr_auc", "annual_cost"):
        assert abs(r[key] - w[key]) < 1e-9 * max(1, abs(w[key])), (name, key, r[key], w[key])
    if kind == "sweep":
        continue
    block = rec[2 * S * k: 2 * S * (k + 1)]
    out.append({"name": name, "kind": kind, "value": value,
                **{m: r[m] for m in ("recall", "recall_ci95", "precision", "pr_auc", "annual_cost", "threshold")},
                "val": u16(np.concatenate([q(b) for b in block[0::2]])),
                "test": u16(np.concatenate([q(b) for b in block[1::2]]))})
write("quality.json", {
    "seeds": S, "n_val": len(ys[0][3]), "n_test": len(ys[0][5]), "eps": EPS,
    "y_val": "".join("".join(map(str, s[3].tolist())) for s in ys),
    "y_test": "".join("".join(map(str, s[5].tolist())) for s in ys),
    "records": len(X), "failures": int(y.sum()),
    "cost_fn": d5.COST_FALSE_NEGATIVE, "cost_fp": d5.COST_FALSE_POSITIVE,
    "per_year": d5.CYCLES_PER_YEAR, "levels": out,
    "sweep": [{"share": r["failure_share"], "recall": r["recall"], "ci": r["recall_ci95"]}
              for r in res["missing_strength_sweep"]],
    "audit": d5.failure_mode_audit(df),
})
