"""docs/data/bearing.json and docs/data/explain.json.

bearing.json: the trained CNN and an 8,192-sample excerpt of each held-out recording.
explain.json: KernelSHAP and LIME attributions for windows from those same excerpts,
computed with demo3's own functions, plus demo3's global summary and concordance study.
"""
import argparse, json, os
import numpy as np
from scipy.io import loadmat
from common import f32, write
import demo2_cnn_cwru as d2
import demo3_xai_shap_lime as d3

ap = argparse.ArgumentParser()
ap.add_argument("--run2", required=True); ap.add_argument("--run3", required=True)
ap.add_argument("--data", required=True)
ap.add_argument("--windows", type=int, default=3, help="explained windows per recording")
a = ap.parse_args()
from tensorflow import keras
model = keras.models.load_model(f"{a.run2}/pmgov_cwru_cnn.keras")
card = json.load(open(f"{a.run2}/model_card.json"))
conv = [l for l in model.layers if l.__class__.__name__ == "Conv1D"]
bns = [l for l in model.layers if l.__class__.__name__ == "BatchNormalization"]
dens = [l for l in model.layers if l.__class__.__name__ == "Dense"]
C = []
for c, b in zip(conv, bns):
    w, bias = c.get_weights(); gamma, beta, mean, var = b.get_weights()
    s = gamma / np.sqrt(var + b.epsilon)
    C.append({"k": w.shape[0], "stride": int(c.strides[0]), "nIn": w.shape[1], "nOut": w.shape[2],
              "w": f32(w), "b": f32(bias), "scale": f32(s), "shift": f32(beta - mean * s)})
D = [{"n": int(l.units), "w": f32(l.get_weights()[0]), "b": f32(l.get_weights()[1])} for l in dens]

N, W = 8192, d2.WINDOW
rpm_nominal = {"0": 1797, "1": 1772, "2": 1750, "3": 1730}
recs = []
for name in card["training_data"]["test_recordings"]:
    mat = loadmat(os.path.join(a.data, name))
    sig, _ = d2.extract_signal(mat)
    sig = d2.to_common_rate(sig, d2.rate_from_filename(name), d2.SAMPLE_RATE)
    x = sig[:N].astype("float32"); lab = d2.class_from_filename(name); load = d2.load_from_filename(name)
    wins = np.stack([x[s:s + W] for s in range(0, N - W + 1, 512)])
    p = model.predict(d2.normalise_per_segment(wins)[..., None], verbose=0)
    recs.append({"file": name, "label": lab, "load": int(load), "rpm": rpm_nominal[load],
                 "signal": f32(x), "python_proba": np.round(p, 6).tolist()})
write("bearing.json", {
    "model": {"classes": d2.CLASS_NAMES, "conv": C, "dense": D}, "fs": d2.SAMPLE_RATE,
    "window": W, "recordings": recs,
    "card": {k: card[k] for k in ("per_class_metrics", "confusion_matrix", "cross_condition_experiment",
                                  "unseen_bearing_experiment",
                                  "parameters")},
    "split": card["training_data"]["segments"], "n_recordings": card["training_data"]["recordings"],
    "gate": card["pmgov"]["tier2_criteria"], "gate_passed": card["pmgov"]["tier2_gate_passed"]})

# ---- explanations, on the same background and reference demo3 used
z = np.load(f"{a.run2}/test_split.npz"); x_te = z["x"]
rng = np.random.default_rng(d3.RANDOM_SEED)
bg = rng.choice(len(x_te), size=min(d3.BACKGROUND_SIZE, len(x_te)), replace=False)
_, labels, freqs = d3.band_edges(window=W); edges, _, _ = d3.band_edges(window=W)
mag, phase, pick = d3.make_reference(x_te[bg])
f = d3.band_to_signal_model(model, mag, phase, window=W)
B = d3.to_band_energy(x_te[bg])
items = []
starts = np.linspace(0, N - W, a.windows).astype(int) // 512 * 512
for ri, r in enumerate(recs):
    sig = np.frombuffer(__import__("base64").b64decode(r["signal"]), "<f4")
    for s in starts:
        xw = d2.normalise_per_segment(sig[None, s:s + W])[..., None]
        p = model.predict(xw, verbose=0)[0]; cls = int(p.argmax()); inst = d3.to_band_energy(xw)
        sh, exp = d3.shap_local_kernel(f, B, inst)
        resid, base, fx = d3.additivity_residual(sh, exp, f, inst, cls)
        lm, lcls, _ = d3.lime_local(f, B, inst, labels)
        sv = sh[:, cls]
        item = {"rec": ri, "start": int(s), "proba": np.round(p, 6).tolist(), "class": cls,
                "surrogate_class": lcls, "surrogate_p": round(fx, 5), "base": round(base, 5),
                "residual": float(f"{resid:.2e}"),
                "shap": [round(float(v), 6) for v in sv], "lime": [round(float(v), 6) for v in lm],
                "energy": [round(float(v), 4) for v in inst.ravel()]}
        if lcls == cls:
            c = d3.concordance(sv, lm)
            item["concordance"] = {k: c[k] for k in ("spearman_rho", "top_k_overlap", "sign_agreement", "concordant")}
        items.append(item)
        print(r["file"], s, d2.CLASS_NAMES[cls], round(float(p[cls]), 3), "surrogate", d2.CLASS_NAMES[lcls],
              item.get("concordance"))
study = json.load(open(f"{a.run3}/concordance_study.json"))
rec = json.load(open(f"{a.run3}/decision_record.json"))
glob = np.load(f"{a.run3}/shap_global.npz")
write("explain.json", {"labels": labels, "edges": np.asarray(edges).tolist(), "items": items,
                       "global": np.round(glob["mean_abs"], 6).tolist(),
                       "global_n": int(glob["n_instances"]),
                       "study": study, "threshold": d3.CONCORDANCE_THRESHOLD,
                       "record": rec["prediction"], "counterfactual": rec["technician_view"]["counterfactual"]})
