"""
PM-GOV Framework — ML Demonstration 4
Multi-component fault classification on the UCI Hydraulic Systems Condition
Monitoring dataset.

Referenced in Chapter 6 (Section 6.4) and Chapter 11 (Scenario B);
documented in Appendix D.

DATASET
    Helwig, N., Pignanelli, E., & Schutze, A. (2015).
    Condition Monitoring of Hydraulic Systems. UCI Machine Learning Repository.
    https://archive.ics.uci.edu/dataset/447/condition+monitoring+of+hydraulic+systems

    2,205 cycles of 60 seconds each from a hydraulic test rig. Seventeen sensors are
    sampled at three different rates, which is the point: this dataset reproduces the
    sampling-rate inconsistency described in Chapter 7, Section 7.1.

        100 Hz (6,000 samples/cycle) : PS1-PS6 (pressure, bar),
                                       EPS1 (motor power, W)          -> 7 channels
         10 Hz   (600 samples/cycle) : FS1, FS2 (volume flow, l/min)  -> 2 channels
          1 Hz    (60 samples/cycle) : TS1-TS4 (temperature, C),
                                       VS1 (vibration, mm/s),
                                       CE (cooling efficiency, %),
                                       CP (cooling power, kW),
                                       SE (efficiency factor, %)      -> 8 channels

    profile.txt gives five target columns per cycle:
        cooler condition (%)        : 3 / 20 / 100
        valve condition              : switching BEHAVIOUR, coded 100 / 90 / 80 / 73 —
                                       optimal / small lag / severe lag / close to
                                       total failure. The codes are not switching
                                       frequencies and not efficiencies.
        internal pump leakage       : 0 / 1 / 2
        hydraulic accumulator (bar) : 130 / 115 / 100 / 90
        stable flag                 : 0 / 1  (whether static conditions had been
                                       reached — a property of the EARLY cycles in the
                                       experimental sequence, not an asset condition)

    Place the extracted .txt files in ./data/hydraulic/

REQUIREMENTS
    python>=3.9  numpy  pandas  scikit-learn>=1.2  matplotlib

RUN
    python demo4_hydraulic_uci.py --data-dir ./data/hydraulic

PM-GOV NOTE
    This demonstration illustrates Chapter 7's feature engineering families on
    heterogeneous multi-rate industrial data, and the Chapter 4 point that a single
    sensor suite supports several independent component-level health models, each
    with its own criticality tier.

CORRECTION NOTICE (Revision 3)
    An earlier revision committed both of the leakage forms Chapter 7, Section 7.1
    names as the most common, in the demonstration that sits two sections away from
    the table warning against them.

    1. TEMPORAL AND GROUP LEAKAGE. The 2,205 cycles are a planned experimental
       SEQUENCE, not exchangeable samples: fault conditions were set in blocks, and
       TS1-TS4, CE, CP and SE drift monotonically with rig warm-up, so the cycle index
       is itself strongly predictive. A random cycle-level split puts temporally
       adjacent, near-identical cycles on both sides. This is why nearly every
       published result on this dataset is 99-100 per cent. The default split is now
       by CONTIGUOUS CYCLE BLOCK with a gap, and the random split is still reported
       beside it so the reader can see the leakage premium. The `stable_flag` target
       is the worst case, since it is a property of the early cycles, and a blocked
       split on it is reported as not interpretable.
    2. PREPROCESSING LEAKAGE. Column medians were fitted over the full matrix
       including the test quarter — Chapter 7's "most common form and the easiest to
       miss". Imputation is now inside a Pipeline and is fitted on the training fold
       alone.

    Three further corrections: crest, shape and impulse factors are now computed on
    the CENTRED signal, because on a 160 bar pressure channel or a 45 C temperature
    channel the DC term dominates and all three collapse to about 1 regardless of
    condition; the spectral-feature gate is now a minimum samples-per-cycle test, so
    the 10 Hz flow channels (600 samples per cycle, and diagnostic for valve lag and
    internal pump leakage) are no longer silently excluded; and spectral centroid is
    reported in Hz rather than in FFT bin index.
"""

import argparse
import json
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

RANDOM_SEED = 42
MIN_SAMPLES_FOR_SPECTRUM = 256   # below this a per-cycle spectrum carries no usable
                                 # structure; at 1 Hz there are 60 samples per cycle
BLOCK_GAP = 50                   # cycles discarded between the train and test blocks

SENSOR_RATES = {
    "PS1": 100, "PS2": 100, "PS3": 100, "PS4": 100, "PS5": 100, "PS6": 100,
    "EPS1": 100, "FS1": 10, "FS2": 10,
    "TS1": 1, "TS2": 1, "TS3": 1, "TS4": 1,
    "VS1": 1, "CE": 1, "CP": 1, "SE": 1,
}
# Channels on which the dimensionless shape indicators are meaningful. Crest, shape
# and impulse factors are defined for zero-mean vibration; VS1 is the only vibration
# channel here. They are computed on the centred signal for every channel, and this
# set records where they are expected to carry information (Chapter 7, Section 7.3).
VIBRATION_CHANNELS = {"VS1"}

# Criticality tiers. These are the SINGLE source of truth for the tier of each
# component model; Chapter 6, Section 6.4 and Appendix D reproduce this table rather
# than restating it, because the tier sets the FN:FP ratio, the threshold, the
# escalation path and the review cadence (Chapter 4, Figure 4.2), and three different
# values for one component is not a cosmetic defect.
#
# Reasoning, stated so the assignment can be argued with:
#   pump_leakage  Tier 2 — loss of the circuit stops production; on this rig it
#                 carries no protective function, so it is production-critical rather
#                 than safety-critical. A pump whose failure releases stored energy or
#                 disables a safety function would be Tier 1 in a real plant.
#   valve         Tier 2 — switching lag degrades cycle time and product quality.
#   accumulator   Tier 2 — a pressure vessel, but the condition values here describe
#                 gas pre-charge loss, which degrades damping rather than creating a
#                 rupture hazard. In a plant, an accumulator inside a pressure-systems
#                 inspection regime is Tier 1 and condition monitoring is supplementary
#                 to the statutory examination, never a substitute for it.
#   cooler        Tier 3 — degraded cooling is tolerable for a period and shows up in
#                 temperature trend long before it stops the circuit.
#   stable_flag   Tier 4 — an experimental artefact, not an asset condition.
TARGETS = {
    "cooler": {"column": 0, "tier": 3,
               "labels": {3: "near total failure", 20: "reduced efficiency", 100: "full efficiency"}},
    "valve": {"column": 1, "tier": 2,
              "labels": {100: "optimal", 90: "small lag", 80: "severe lag",
                         73: "close to total failure"}},
    "pump_leakage": {"column": 2, "tier": 2,
                     "labels": {0: "no leakage", 1: "weak leakage", 2: "severe leakage"}},
    "accumulator": {"column": 3, "tier": 2,
                    "labels": {130: "optimal", 115: "slightly reduced", 100: "severely reduced",
                               90: "close to total failure"}},
    "stable_flag": {"column": 4, "tier": 4,
                    "labels": {0: "conditions stable", 1: "static conditions not yet reached"},
                    "blocked_split_uninterpretable": True},
}


# --------------------------------------------------------------------------- data
def load_sensor(data_dir, name):
    path = os.path.join(data_dir, f"{name}.txt")
    if not os.path.exists(path):
        return None
    return pd.read_csv(path, sep="\t", header=None).to_numpy(dtype="float64")


def load_profile(data_dir):
    path = os.path.join(data_dir, "profile.txt")
    if not os.path.exists(path):
        raise SystemExit(f"profile.txt not found in {data_dir}")
    return pd.read_csv(path, sep="\t", header=None).to_numpy(dtype="float64")


# --------------------------------------------------------- feature engineering
def time_domain_features(cycle):
    """The Chapter 7, Section 7.3 time-domain family, computed per sensor per cycle.

    Crest, shape and impulse factors are computed on the CENTRED signal. They are
    defined for zero-mean vibration; on PS1-PS6 at about 160 bar, or TS1-TS4 at about
    45 C, the DC term dominates the RMS and the mean absolute value, and all three
    collapse to approximately 1 whatever the condition — three noise features per
    channel, which an earlier revision produced about 36 of. Centring makes them
    interpretable. Note that they are amplitude-normalised but NOT speed- or
    load-invariant, and are in fact known to be load-sensitive, so they are not a
    substitute for operating-point conditioning.
    """
    x = np.asarray(cycle, dtype="float64")
    mean = x.mean()
    sd = x.std()
    sd_safe = sd if sd > 0 else 1.0
    rms = float(np.sqrt(np.mean(x ** 2)))
    peak = float(np.max(np.abs(x)))
    centred = x - mean
    c_rms = float(np.sqrt(np.mean(centred ** 2)))
    c_peak = float(np.max(np.abs(centred)))
    c_mabs = float(np.mean(np.abs(centred)))
    return {
        "mean": float(mean),
        "std": float(sd),
        "rms": rms,
        "min": float(x.min()),
        "max": float(x.max()),
        "ptp": float(np.ptp(x)),
        "skew": float(np.mean((centred / sd_safe) ** 3)),
        "kurtosis": float(np.mean((centred / sd_safe) ** 4)),
        "crest_factor_centred": float(c_peak / c_rms) if c_rms else 0.0,
        "shape_factor_centred": float(c_rms / c_mabs) if c_mabs else 0.0,
        "impulse_factor_centred": float(c_peak / c_mabs) if c_mabs else 0.0,
        # Trend features: a hydraulic cycle has structure, and the slope across it
        # distinguishes a degraded component from a merely different operating point.
        "slope": float(np.polyfit(np.arange(len(x)), x, 1)[0]) if len(x) > 2 else 0.0,
        "first_quarter_mean": float(x[:max(len(x) // 4, 1)].mean()),
        "last_quarter_mean": float(x[-max(len(x) // 4, 1):].mean()),
    }


def frequency_features(cycle, rate, n_bands=4):
    """Band energies for any channel with enough samples per cycle for a spectrum.

    The gate is a minimum SAMPLES-PER-CYCLE test, not a sampling-rate test. At 1 Hz
    there are 60 points per cycle and no usable spectrum, which is the real
    constraint; an earlier revision gated on rate >= 100 Hz and so excluded FS1 and
    FS2, which have 600 samples per cycle — ample — while flow pulsation is
    diagnostic for valve lag and internal pump leakage, two of the four condition
    targets. Not every feature family applies to every channel (Chapter 7, Section
    7.1), but the test has to be the one that matters.

    spectral_centroid is returned in HERTZ. An earlier revision returned it in FFT
    bin index units and named it without units, which made it incomparable across
    channels sampled at different rates.
    """
    x = np.asarray(cycle, dtype="float64")
    if len(x) < MIN_SAMPLES_FOR_SPECTRUM:
        return {}
    spec = np.abs(np.fft.rfft(x - x.mean())) ** 2
    freqs = np.fft.rfftfreq(len(x), d=1.0 / rate)
    edges = np.linspace(0, len(spec), n_bands + 1).astype(int)
    out = {}
    total = spec.sum() or 1.0
    for i in range(n_bands):
        band = spec[edges[i]:edges[i + 1]]
        lo = freqs[edges[i]]
        hi = freqs[min(edges[i + 1], len(freqs) - 1)]
        # The band limits go in the feature NAME, not in the matrix: they are constant
        # for a given channel, so as columns they would be zero-variance noise.
        tag = f"band{i+1}_{lo:.0f}to{hi:.0f}Hz"
        out[f"{tag}_energy"] = float(np.log1p(band.sum()))
        out[f"{tag}_ratio"] = float(band.sum() / total)
    out["spectral_centroid_hz"] = float((freqs * spec).sum() / total)
    return out


def build_feature_matrix(data_dir):
    frames, names = [], []
    for sensor, rate in SENSOR_RATES.items():
        raw = load_sensor(data_dir, sensor)
        if raw is None:
            print(f"      {sensor}: file not found, skipping")
            continue
        rows = []
        for cycle in raw:
            f = time_domain_features(cycle)
            f.update(frequency_features(cycle, rate))
            rows.append(f)
        df = pd.DataFrame(rows)
        df.columns = [f"{sensor}_{c}" for c in df.columns]
        frames.append(df)
        names.append(sensor)
        print(f"      {sensor:5s} ({rate:3d} Hz, {raw.shape[1]:5d} samples/cycle) "
              f"-> {df.shape[1]:2d} features")
    if not frames:
        raise SystemExit("No sensor files could be read.")
    X = pd.concat(frames, axis=1)
    print(f"      total: {X.shape[1]} features across {len(names)} sensors, {X.shape[0]} cycles")
    return X


# --------------------------------------------------------------------------- model
def blocked_split(n, test_size=0.25, gap=BLOCK_GAP):
    """Contiguous-block split: train on the early cycles, test on the late ones.

    The 2,205 cycles are an experimental sequence. A gap is discarded between the two
    blocks so that the boundary cycles, which are the most similar pair in the whole
    dataset, do not straddle the split.
    """
    n_test = int(round(n * test_size))
    test_start = n - n_test
    train_end = max(1, test_start - gap)
    tr = np.arange(0, train_end)
    te = np.arange(test_start, n)
    return tr, te


def make_pipeline(seed=RANDOM_SEED):
    """Imputation INSIDE the pipeline, so the medians are fitted on the training fold.

    Chapter 7, Section 7.1 calls preprocessing leakage "the most common form and the
    easiest to miss". Fitting column medians over the whole matrix, including the test
    quarter, before splitting is exactly that, and an earlier revision did it.

    class_weight="balanced" is inverse-frequency CLASS REBALANCING. It is not the
    cost-sensitive learning of Chapter 7, Section 7.4, which requires an explicit
    FN:FP cost ratio approved by the Economic Layer. On these near-balanced targets it
    does almost nothing, and it is retained only so that the minority condition states
    are not ignored outright.
    """
    return Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("rf", RandomForestClassifier(
            n_estimators=400, max_depth=None, min_samples_leaf=2,
            class_weight="balanced", random_state=seed, n_jobs=-1)),
    ])


def train_target(X, y, target_name, spec, out_dir, seed=RANDOM_SEED):
    """One independent model per hydraulic component, tiered separately.

    Reported twice: on a BLOCKED split, which is the defensible number, and on a
    random split, which is what nearly every published result on this dataset uses.
    The difference between them is the leakage premium, and showing it is the point.
    """
    tr_i, te_i = blocked_split(len(y))
    x_tr, x_te = X.iloc[tr_i], X.iloc[te_i]
    y_tr, y_te = y[tr_i], y[te_i]

    blocked_ok = (len(np.unique(y_tr)) == len(np.unique(y))
                  and len(np.unique(y_te)) == len(np.unique(y))
                  and not spec.get("blocked_split_uninterpretable"))
    if not blocked_ok:
        print(f"\n   --- {target_name}: blocked split not interpretable "
              f"(classes present in train {sorted(np.unique(y_tr).tolist())}, "
              f"test {sorted(np.unique(y_te).tolist())}"
              f"{'; target is a property of the early cycles' if spec.get('blocked_split_uninterpretable') else ''}"
              f") — reporting the random split only, as optimistic ---")
        tr_i, te_i = train_test_split(np.arange(len(y)), test_size=0.25,
                                      random_state=seed, stratify=y)
        x_tr, x_te = X.iloc[tr_i], X.iloc[te_i]
        y_tr, y_te = y[tr_i], y[te_i]

    clf = make_pipeline(seed)
    clf.fit(x_tr, y_tr)
    y_pred = clf.predict(x_te)

    # The leakage premium: the same model and features under a random split.
    random_ref = None
    if blocked_ok:
        r_tr, r_te = train_test_split(np.arange(len(y)), test_size=0.25,
                                      random_state=seed, stratify=y)
        rclf = make_pipeline(seed)
        rclf.fit(X.iloc[r_tr], y[r_tr])
        r_pred = rclf.predict(X.iloc[r_te])
        r_rep = classification_report(y[r_te], r_pred, labels=sorted(np.unique(y)),
                                      output_dict=True, zero_division=0)
        random_ref = {
            "split": "random stratified 75/25 by cycle — LEAKY on this dataset",
            "accuracy": float(r_rep["accuracy"]),
            "macro_f1": float(r_rep["macro avg"]["f1-score"]),
            "worst_class_recall": float(min(
                r_rep[str(c)]["recall"] for c in sorted(np.unique(y)))),
        }

    classes = sorted(np.unique(y))
    label_names = [str(spec["labels"].get(int(c), c)) for c in classes]
    report = classification_report(y_te, y_pred, labels=classes, target_names=label_names,
                                   output_dict=True, zero_division=0)
    cm = confusion_matrix(y_te, y_pred, labels=classes)

    print(f"\n   --- {target_name} (PM-GOV Tier {spec['tier']}) ---")
    print(classification_report(y_te, y_pred, labels=classes, target_names=label_names,
                                zero_division=0))

    # Permutation importance is preferred over impurity importance, but not for the
    # reason an earlier revision gave. Impurity scores ARE biased toward features with
    # many distinct values; they are not thereby biased toward the 100 Hz channels,
    # because every feature here is a per-cycle AGGREGATE and TS1_mean has essentially
    # as many distinct values over 2,205 cycles as PS1_mean does. The real reason to
    # prefer permutation importance is that impurity importance is computed on the
    # training data and rewards overfitting.
    #
    # CAVEAT, which matters more than the choice: these features are heavily
    # collinear — mean, rms, min and max of one channel move together — and
    # permutation importance splits and deflates the importance of a genuinely
    # informative channel across its correlated features. A low score here is not
    # evidence that a channel carries no information. Grouped permutation by channel
    # is the right follow-up.
    perm = permutation_importance(clf, x_te, y_te, n_repeats=8,
                                  random_state=seed, n_jobs=-1)
    order = np.argsort(perm.importances_mean)[-15:]
    top = {X.columns[i]: float(perm.importances_mean[i]) for i in order[::-1]}

    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.barh(range(len(order)), perm.importances_mean[order], color="#2E75B6",
            xerr=perm.importances_std[order], capsize=2)
    ax.set_yticks(range(len(order)), [X.columns[i] for i in order], fontsize=8)
    ax.set_xlabel("permutation importance")
    ax.set_title(f"Appendix D — feature importance, {target_name} "
                 f"(Tier {spec['tier']})", fontsize=10)
    ax.grid(axis="x", alpha=.3)
    fig.tight_layout(); fig.savefig(f"{out_dir}/fig_d_{target_name}_importance.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.8, 5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(classes)), label_names, rotation=30, ha="right", fontsize=8)
    ax.set_yticks(range(len(classes)), label_names, fontsize=8)
    ax.set_xlabel("predicted"); ax.set_ylabel("actual")
    ax.set_title(f"Appendix D — confusion matrix, {target_name}", fontsize=10)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=9,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.colorbar(im, ax=ax, shrink=.85)
    fig.tight_layout(); fig.savefig(f"{out_dir}/fig_d_{target_name}_confusion.png", dpi=150)
    plt.close(fig)

    # The worst-case recall across classes is the governing metric, not accuracy.
    worst = min(report[n]["recall"] for n in label_names)
    return {
        "target": target_name,
        "pmgov_tier": spec["tier"],
        "classes": {str(c): spec["labels"].get(int(c), str(c)) for c in classes},
        "split": ("contiguous cycle block, train on early cycles, test on late, "
                  f"{BLOCK_GAP}-cycle gap" if blocked_ok else
                  "random stratified 75/25 — OPTIMISTIC; a blocked split on this "
                  "target is not interpretable"),
        "split_is_defensible": bool(blocked_ok),
        "random_split_reference": random_ref,
        "leakage_premium_accuracy": (None if not random_ref else
                                     float(random_ref["accuracy"] - report["accuracy"])),
        "accuracy": float(report["accuracy"]),
        "macro_f1": float(report["macro avg"]["f1-score"]),
        "worst_class_recall": float(worst),
        "per_class": {n: {"precision": float(report[n]["precision"]),
                          "recall": float(report[n]["recall"]),
                          "f1": float(report[n]["f1-score"]),
                          "support": int(report[n]["support"])} for n in label_names},
        "confusion_matrix": cm.tolist(),
        "top_features": top,
    }


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="PM-GOV ML Demonstration 4 — UCI hydraulic systems")
    ap.add_argument("--data-dir", default="./data/hydraulic")
    ap.add_argument("--out-dir", default="./outputs/demo4")
    ap.add_argument("--targets", nargs="*", default=list(TARGETS.keys()))
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    np.random.seed(RANDOM_SEED)

    print("[1/4] building multi-rate feature matrix")
    X = build_feature_matrix(args.data_dir)
    profile = load_profile(args.data_dir)
    if len(profile) != len(X):
        raise SystemExit(f"profile rows ({len(profile)}) != sensor cycles ({len(X)})")

    print("[2/4] marking non-finite values (imputation happens inside the pipeline)")
    X = X.replace([np.inf, -np.inf], np.nan)
    missing = int(X.isna().sum().sum())
    print(f"      {missing} non-finite feature values left as NaN; the median imputer "
          f"is fitted on the training fold only")

    print("[3/4] training one model per component (blocked split, random split beside it)")
    results = []
    for name in args.targets:
        spec = TARGETS[name]
        y = profile[:, spec["column"]].astype(int)
        results.append(train_target(X, y, name, spec, args.out_dir))

    print("\n[4/4] writing registry entries")
    summary = {
        "demonstration": "PM-GOV ML Demonstration 4 — hydraulic systems",
        "dataset": {
            "name": "UCI Condition Monitoring of Hydraulic Systems",
            "doi": "10.24432/C5CW21",
            "cycles": int(len(X)),
            "features": int(X.shape[1]),
            "sensor_rates_hz": SENSOR_RATES,
            "citation": "Helwig, N., Pignanelli, E., & Schutze, A. (2015). Condition monitoring "
                        "of hydraulic systems. UCI Machine Learning Repository.",
        },
        "method": {
            "features": "time-domain (13 per sensor, with crest/shape/impulse factors "
                        "computed on the centred signal) plus frequency band energies and "
                        "spectral centroid in Hz for every channel with at least "
                        f"{MIN_SAMPLES_FOR_SPECTRUM} samples per cycle, which includes the "
                        "10 Hz flow channels (600 samples) and excludes the 1 Hz channels "
                        "(60 samples)",
            "model": "Pipeline(SimpleImputer(median) -> RandomForestClassifier("
                     "n_estimators=400, class_weight='balanced'))",
            "imputation": "fitted inside the pipeline on the training fold only, to avoid "
                          "the preprocessing leakage of Chapter 7, Section 7.1",
            "class_weight": "inverse-frequency class rebalancing, NOT the cost-sensitive "
                            "learning of Chapter 7, Section 7.4",
            "importance": "permutation importance on the held-out split, preferred because "
                          "impurity importance is computed on training data and rewards "
                          "overfitting. These features are heavily collinear, which deflates "
                          "the importance of informative channels; grouped permutation by "
                          "channel is the right follow-up.",
            "split": f"contiguous cycle block with a {BLOCK_GAP}-cycle gap by default; the "
                     "random stratified split is reported beside it as the leakage premium",
        },
        "results": results,
        "pmgov": {
            "note": "Five independent component-level models from one sensor suite, each "
                    "carrying its own criticality tier and therefore its own threshold, "
                    "escalation path and review cadence (Chapter 4). The tier values in "
                    "this file are the single source of truth; Chapter 6, Section 6.4 and "
                    "Appendix D reproduce them.",
            "tiers": {k: v["tier"] for k, v in TARGETS.items()},
            "governing_metric": "worst-class recall, not accuracy",
            "known_limitations": [
                "Test-rig data under controlled fault injection; field hydraulic circuits "
                "exhibit compound and progressive faults this dataset does not contain.",
                "Cycle-level classification assumes a repeating duty cycle; continuous-duty "
                "circuits require a windowing strategy instead.",
                "The stable_flag target is an experimental artefact, not an asset condition; "
                "it is modelled here only to show tier differentiation, and because it is a "
                "property of the early cycles a blocked split on it is not interpretable.",
                "Task difficulty is very uneven: cooler condition is near-trivial and valve "
                "switching behaviour is the hard target. A single pooled accuracy band "
                "across targets hides that, which is why results are reported per target.",
                "No order tracking or operating-point conditioning is applied, so the "
                "features are not load- or speed-invariant.",
            ],
        },
    }
    with open(f"{args.out_dir}/results.json", "w") as fh:
        json.dump(summary, fh, indent=2)

    print("\n   Summary — worst-class recall by component (the governing metric):")
    for r in results:
        prem = r.get("leakage_premium_accuracy")
        prem_txt = f"  leakage premium {prem:+.4f}" if prem is not None else ""
        print(f"     {r['target']:14s} Tier {r['pmgov_tier']}  "
              f"accuracy {r['accuracy']:.4f}  worst-class recall "
              f"{r['worst_class_recall']:.4f}{prem_txt}")
    print("\n   Leakage premium is the accuracy a random split buys over a blocked one.")
    print("   It is the quantity nearly every published result on this dataset includes.")
    print(f"\nDone. Artefacts in {args.out_dir}")


if __name__ == "__main__":
    main()
