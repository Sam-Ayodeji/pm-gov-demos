"""docs/data/summary.json — the headline figure for each demonstration, for the overview."""
import json, os
from common import OUT, write
L = lambda n: json.load(open(os.path.join(OUT, n)))
r, b, x, h, q = (L(n) for n in ("rul.json", "bearing.json", "explain.json", "hydraulic.json", "quality.json"))
ub = b["card"]["unseen_bearing_experiment"]
g = {k: v for k, v in h["targets"].items() if v["defensible"]}
w = max(g, key=lambda k: g[k]["premium"])
lv = {(l["kind"], l["value"]): l for l in q["levels"]}
write("summary.json", {
    "rmse": r["test_metrics"]["rmse"], "late": r["test_metrics"]["late_prediction_rate"],
    "coverage": r["uncertainty"]["realised_coverage"],
    # Fault classes only: the single healthy bearing is never "unseen".
    "bearing_seen": sum(m["recall"] for m in b["card"]["per_class_metrics"][1:]) / 3,
    "bearing_unseen": sum(m["recall"] for m in ub["per_class_metrics"][1:]) / 3, "gate_seen": b["gate_passed"], "gate_unseen": ub["tier2_gate_passed"],
    "alerts": len(x["items"]), "agree": sum(1 for i in x["items"] if i.get("concordance", {}).get("concordant")),
    "no_verdict": sum(1 for i in x["items"] if "concordance" not in i),
    "hyd_target": w, "hyd_shuffled": g[w]["random"]["accuracy"], "hyd_blocked": g[w]["accuracy"],
    "dq_clean": lv[("clean", None)]["recall"], "dq_random": lv[("missing_random", .1)]["recall"],
    "dq_failures": lv[("missing_class_dependent", .1)]["recall"]})
