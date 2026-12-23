"""docs/data/rul.json — the trained LSTM and the 100 FD001 test engines."""
import argparse, json
import numpy as np
from common import f32, write
import demo1_lstm_cmapss as d1

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True); ap.add_argument("--data", required=True)
a = ap.parse_args()
from tensorflow import keras
model = keras.models.load_model(f"{a.run}/pmgov_rul_lstm.keras")
card = json.load(open(f"{a.run}/model_card.json"))
scaler = json.load(open(f"{a.run}/scaler.json"))
F = d1.FEATURE_COLUMNS
truth = d1.load_split(a.data, "RUL_FD001.txt").iloc[:, :1]
raw = d1.load_split(a.data, "test_FD001.txt")
te = d1.add_test_rul(raw, truth)
lstm = [l for l in model.layers if l.__class__.__name__ == "LSTM"]
dens = [l for l in model.layers if l.__class__.__name__ == "Dense"]


def L(l):
    W, U, b = l.get_weights()
    return {"units": int(l.units), "W": f32(W), "U": f32(U), "b": f32(b)}


def D(l):
    w, b = l.get_weights()
    return {"n": int(l.units), "w": f32(w), "b": f32(b)}


sc = d1.apply_scaler(te, {"min": scaler["min"], "span": scaler["span"]}, F)
x, y, units = d1.last_sequence_per_unit(sc, F)
pred = np.clip(model.predict(x, verbose=0).ravel(), 0, d1.RUL_CLIP)
write("rul.json", {
    "model": {"sequence_length": d1.SEQUENCE_LENGTH, "rul_clip": d1.RUL_CLIP, "dropout": .2,
              "features": F, "lstm1": L(lstm[0]), "lstm2": L(lstm[1]),
              "dense1": D(dens[0]), "dense2": D(dens[1])},
    "scaler": {"min": [scaler["min"][c] for c in F], "span": [scaler["span"][c] for c in F]},
    "units": units.tolist(),
    "cycles": te.groupby("unit").size().tolist(),
    "end_rul": truth.iloc[:, 0].astype(int).tolist(),
    "raw": f32(te[F].to_numpy()),
    "python_prediction": [round(float(v), 4) for v in pred],
    "test_metrics": card["test_metrics"], "uncertainty": card["uncertainty"],
    "drift": card["governance_failure_scenario"],
    "engines_train": card["training_data"]["engines_train"],
})
