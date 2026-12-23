"""Generate FIXTURES shaped like all four datasets, for pipeline testing only.

These are NOT the datasets. They reproduce the file layout, column structure and
class ratios closely enough to exercise every code path in Demonstrations 1-5
without a download, so that a reader can check the code runs before obtaining the
real data — and so that the authors can verify it without redistributing anything.

NO RESULT OBTAINED ON A FIXTURE MAY BE REPORTED AS A RESULT. Fixtures are smaller
than the real files and their generating processes are inventions. See Appendix H.7,
which records exactly what was and was not run on real data.

Scale reductions, stated so nothing here is mistaken for the real thing:
    C-MAPSS   : 40 train engines, 20 test engines (real FD001: 100 and 100)
    CWRU      : 32 synthetic recordings, 4 classes x 4 loads x 2 severities
    Hydraulic : 600 cycles, with per-cycle sample counts reduced
                (real: 2,205 cycles; 6,000 / 600 / 60 samples per cycle)
    AI4I      : 10,000 records, the real size; see make_fixture.py

RUN
    python make_fixtures.py --out-dir ./data
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy.io import savemat

SEED = 11


# ------------------------------------------------------------------- C-MAPSS
def cmapss(out_dir, rng, n_train=40, n_test=20, n_sensors=21):
    """Turbofan-shaped run-to-failure trajectories: 26 whitespace-separated columns."""
    os.makedirs(out_dir, exist_ok=True)
    const = {1, 5, 6, 10, 16, 18, 19}          # held constant, as in real FD001

    def trajectory(unit, n_cycles):
        t = np.arange(1, n_cycles + 1)
        frac = t / n_cycles
        rows = {"unit": np.full(n_cycles, unit), "cycle": t}
        for i in (1, 2, 3):
            rows[f"op_{i}"] = rng.normal(0, 0.002, n_cycles)
        for s in range(1, n_sensors + 1):
            if s in const:
                rows[f"s{s}"] = np.full(n_cycles, [0.0, 100.0, 518.67][s % 3])
                continue
            drift = (frac ** rng.uniform(1.5, 3.0)) * rng.uniform(1.0, 4.0)
            sign = 1.0 if s % 2 else -1.0
            rows[f"s{s}"] = (rng.uniform(500, 1600) + sign * drift
                             + rng.normal(0, 0.3, n_cycles))
        return pd.DataFrame(rows)

    train = pd.concat([trajectory(u, int(rng.integers(130, 300)))
                       for u in range(1, n_train + 1)], ignore_index=True)
    train.to_csv(os.path.join(out_dir, "train_FD001.txt"), sep=" ",
                 header=False, index=False)

    test_parts, truths = [], []
    for u in range(1, n_test + 1):
        full = int(rng.integers(140, 300))
        cut = int(full * rng.uniform(0.45, 0.9))
        traj = trajectory(u, full).iloc[:cut].copy()
        test_parts.append(traj)
        truths.append(full - cut)
    pd.concat(test_parts, ignore_index=True).to_csv(
        os.path.join(out_dir, "test_FD001.txt"), sep=" ", header=False, index=False)
    pd.DataFrame({"rul": truths}).to_csv(
        os.path.join(out_dir, "RUL_FD001.txt"), sep=" ", header=False, index=False)
    print(f"  C-MAPSS fixture: {n_train} train / {n_test} test engines -> {out_dir}")


# ---------------------------------------------------------------------- CWRU
def cwru(out_dir, rng, fs=12_000, seconds=1.2):
    """Vibration-shaped recordings: a resonance amplitude-modulated at a defect rate.

    Built the way a real bearing signal is built, so that the envelope spectrum in
    Demonstration 2 has something to find: impacts at the defect frequency excite a
    high-frequency structural resonance, and the defect rate appears in the ENVELOPE,
    not as a line in the raw spectrum.
    """
    os.makedirs(out_dir, exist_ok=True)
    n = int(fs * seconds)
    t = np.arange(n) / fs
    # Defect rates scale with shaft speed, as they do across CWRU's load conditions.
    speeds = {"0": 1797, "1": 1772, "2": 1750, "3": 1730}
    ratios = {"inner": 5.4152, "outer": 3.5848, "ball": 4.7135}   # x shaft frequency
    prefix = {"normal": "normal", "inner": "ir", "outer": "or", "ball": "b"}
    count = 0
    for cls in ("normal", "inner", "outer", "ball"):
        for load, rpm in speeds.items():
            for sev in ("007", "014"):
                if cls == "normal" and sev != "007":
                    continue
                fr = rpm / 60.0
                resonance = rng.uniform(3000, 4200)
                sig = 0.02 * rng.normal(0, 1, n)
                sig += 0.05 * np.sin(2 * np.pi * fr * t)            # shaft imbalance
                if cls != "normal":
                    rate = ratios[cls] * fr
                    amp = 0.5 if sev == "007" else 1.1
                    # Impact train: a decaying burst at every defect period.
                    phase = (t * rate) % 1.0
                    burst = np.exp(-phase * 55.0)
                    sig += amp * burst * np.sin(2 * np.pi * resonance * t)
                else:
                    sig += 0.04 * np.sin(2 * np.pi * resonance * t)
                name = f"{prefix[cls]}{'' if cls == 'normal' else sev}_{load}.mat"
                savemat(os.path.join(out_dir, name),
                        {f"X{100 + count:03d}_DE_time": sig.reshape(-1, 1)})
                count += 1
    # Extra baselines so `normal` is not absurdly rare, as in the real archive.
    for load in speeds:
        sig = 0.02 * rng.normal(0, 1, n) + 0.05 * np.sin(2 * np.pi * 29.9 * t)
        savemat(os.path.join(out_dir, f"baseline_{load}.mat"),
                {f"X{200 + count:03d}_DE_time": sig.reshape(-1, 1)})
        count += 1
    print(f"  CWRU fixture: {count} recordings -> {out_dir}")


# ----------------------------------------------------------------- hydraulic
def hydraulic(out_dir, rng, n_cycles=600, n_fast=600, n_mid=300, n_slow=60):
    """Hydraulic-rig-shaped files, one row per cycle, tab separated.

    Condition states are set in INTERLEAVED blocks rather than one long block per
    state, so that a blocked split contains every class on both sides. The real rig
    data is blocked more coarsely, which is precisely why a random split on it leaks.
    """
    os.makedirs(out_dir, exist_ok=True)
    cooler = np.array([3, 20, 100])
    valve = np.array([100, 90, 80, 73])
    pump = np.array([0, 1, 2])
    acc = np.array([130, 115, 100, 90])
    rows = []
    for i in range(n_cycles):
        blk = i // 12
        rows.append((cooler[blk % 3], valve[(blk // 3) % 4], pump[(blk // 2) % 3],
                     acc[(blk // 5) % 4], 1 if i < 30 else 0))
    prof = np.array(rows, dtype=float)
    np.savetxt(os.path.join(out_dir, "profile.txt"), prof, fmt="%d", delimiter="\t")

    warm = np.linspace(0, 1, n_cycles)        # rig warm-up drift, as in the real data
    for name, length in ([(f"PS{i}", n_fast) for i in range(1, 7)]
                         + [("EPS1", n_fast), ("FS1", n_mid), ("FS2", n_mid)]
                         + [(f"TS{i}", n_slow) for i in range(1, 5)]
                         + [("VS1", n_slow), ("CE", n_slow), ("CP", n_slow),
                            ("SE", n_slow)]):
        base = {"PS": 160.0, "EP": 2400.0, "FS": 9.5, "TS": 45.0,
                "VS": 0.6, "CE": 30.0, "CP": 1.8, "SE": 55.0}[name[:2]]
        out = np.empty((n_cycles, length))
        for i in range(n_cycles):
            cool, val, pmp, ac, _ = prof[i]
            level = base * (1 + 0.04 * warm[i])
            if name.startswith("TS"):
                level *= 1 + 0.25 * (cool == 3) + 0.08 * (cool == 20)
            if name.startswith("PS"):
                level *= 1 - 0.07 * (pmp == 2) - 0.03 * (pmp == 1)
            if name.startswith("FS"):
                level *= 1 - 0.10 * (val == 73) - 0.04 * (val == 80)
            ripple = (0.02 * level * np.sin(np.linspace(0, 8 * np.pi, length))
                      * (1 + 0.5 * (ac == 90)))
            out[i] = level + ripple + rng.normal(0, 0.01 * level, length)
        np.savetxt(os.path.join(out_dir, f"{name}.txt"), out, fmt="%.4f", delimiter="\t")
    print(f"  Hydraulic fixture: {n_cycles} cycles, 17 channels -> {out_dir}")


def main():
    ap = argparse.ArgumentParser(description="Generate dataset-shaped fixtures")
    ap.add_argument("--out-dir", default="./data")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--only", nargs="*", default=["cmapss", "cwru", "hydraulic"])
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    print("Generating FIXTURES — not datasets. No result from these may be reported.")
    if "cmapss" in args.only:
        cmapss(os.path.join(args.out_dir, "cmapss"), rng)
    if "cwru" in args.only:
        cwru(os.path.join(args.out_dir, "cwru"), rng)
    if "hydraulic" in args.only:
        hydraulic(os.path.join(args.out_dir, "hydraulic"), rng)
    print("Done. For AI4I 2020, run make_fixture.py.")


if __name__ == "__main__":
    main()
