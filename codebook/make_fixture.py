"""Generate an AI4I-2020-shaped FIXTURE for pipeline testing only.

This is NOT the AI4I 2020 dataset. It reproduces the documented variable
structure and failure-mode rules at a comparable class ratio so that
demo5_data_quality.py can be executed without the download. For any reported
result, use the real dataset from archive.ics.uci.edu/dataset/601.
"""
import numpy as np, pandas as pd
rng = np.random.default_rng(11); n = 10000
air = pd.Series(rng.normal(300, 2, n)).rolling(60, min_periods=1).mean().to_numpy()
gap = pd.Series(rng.normal(9.3, 0.9, n)).rolling(3, min_periods=1).mean().to_numpy()
proc = air + gap
torque = np.clip(rng.normal(40, 7, n), 3.8, 76.6)
speed = np.clip(rng.normal(1500, 130, n), 1168, 2886)
typ = rng.choice(list("LMH"), n, p=[.5, .3, .2]); inc = {"L": 5, "M": 3, "H": 2}
wear = np.zeros(n); w = 0.0; lim_w = rng.uniform(200, 240, n)
for i in range(n):
    w += inc[typ[i]] * rng.uniform(.5, 1.5)
    if w > lim_w[i]: w = 0.0
    wear[i] = w
twf = (wear >= lim_w * 0.96) & (rng.random(n) < 0.55)      # tool fails rather than replaced
hdf = ((proc - air) < 8.6) & (speed < 1380)
power = torque * speed * 2 * np.pi / 60
pwf = (power < 3500) | (power > 9000)
lim = {"L": 10400, "M": 11200, "H": 12000}
osf = np.array([wear[i] * torque[i] > lim[typ[i]] for i in range(n)])
rnf = rng.random(n) < 0.0005
mf = (twf | hdf | pwf | osf | rnf).astype(int)
print("TWF", twf.sum(), "HDF", hdf.sum(), "PWF", pwf.sum(), "OSF", osf.sum(),
      "RNF", rnf.sum(), "| total", mf.sum(), f"{mf.mean():.2%}")
pd.DataFrame({
    "UDI": np.arange(1, n + 1),
    "Product ID": [t + str(10000 + i) for i, t in enumerate(typ)], "Type": typ,
    "Air temperature [K]": air.round(1), "Process temperature [K]": proc.round(1),
    "Rotational speed [rpm]": speed.round().astype(int), "Torque [Nm]": torque.round(1),
    "Tool wear [min]": wear.round().astype(int), "Machine failure": mf,
    "TWF": twf.astype(int), "HDF": hdf.astype(int), "PWF": pwf.astype(int),
    "OSF": osf.astype(int), "RNF": rnf.astype(int),
}).to_csv("data/ai4i2020_fixture.csv", index=False)
