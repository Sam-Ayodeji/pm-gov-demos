"""
PM-GOV Framework — ML Demonstration 5
Data quality degradation study on the AI4I 2020 Predictive Maintenance Dataset.

Referenced in Chapter 7 (Section 7.7); documented in Appendix E.

PURPOSE
    Illustrate the MECHANISM by which data defects destroy failure-class recall, and
    translate that into modelled cost at a cost-optimal operating point. The study
    shows how defects propagate; it does NOT calibrate the Chapter 7 Section 7.2
    composite score, and Section 7.2's own PROVISIONAL HEURISTIC box says so. See the
    correction notice below.

DATASET
    AI4I 2020 Predictive Maintenance Dataset, UCI Machine Learning Repository.
    https://archive.ics.uci.edu/dataset/601   DOI 10.24432/C5HS5C   CC BY 4.0
    Download ai4i2020.csv into ./data/

    10,000 records. Features: air temperature [K], process temperature [K],
    rotational speed [rpm], torque [Nm], tool wear [min], product quality (L/M/H).
    Targets: Machine failure (binary) plus five mode flags TWF, HDF, PWF, OSF, RNF.

    Mode counts are computed FROM THE CSV at run time and compared against the
    dataset description's prose counts, because the two do not reconcile — see
    `failure_mode_audit()`. The records are independent synthetic product instances:
    UDI is a row index, there is no timestamp and no time ordering.

    This dataset is used because its GENERATING RULES are documented, so degradation
    can be introduced deliberately and its effect measured. The published flags do
    not fully reconcile with those rules, which is itself an apposite illustration
    for a chapter about label quality.

REQUIREMENTS
    python>=3.9  numpy  pandas  scikit-learn>=1.2  matplotlib
    scikit-learn 1.2 is a hard floor: class_weight on
    HistGradientBoostingClassifier was added in that release.

RUN
    python demo5_data_quality.py --data ./data/ai4i2020.csv

CORRECTION NOTICE (Revision 3)
    Five defects were corrected after technical review. See Appendix H.7.

    1. OPERATING POINT. Every cost figure was computed at the default 0.5 decision
       threshold, while Chapter 8 Section 8.4 derives the operating point from these
       same cost parameters as p* = 2,400 / (2,400 + 120,000) = 0.0196, about 2 per
       cent. Costs at 0.5 were the cost of an operating point the book itself says is
       wrong by a factor of twenty-five, and the degradation curves partly measured
       miscalibration drift at a fixed arbitrary threshold rather than loss of
       information. The threshold is now chosen on the VALIDATION split by minimising
       expected cost, applied unchanged to the test split, and recorded. PR-AUC is
       reported alongside as a threshold-free companion, and the validation split —
       which was previously constructed, printed and never used — now does this work.
    2. REGIME NAMING. Two "realistic" regimes relied on row adjacency meaning
       temporal adjacency, in a shuffled frame, on a dataset with no time axis at
       all. AI4I has no process cycle to displace a label along. The regimes are now
       named for what they actually are: CLASS-DEPENDENT MISSINGNESS and LABEL
       TRANSFER BETWEEN RECORDS. The historian-gap and work-order-timestamp framing
       has been removed from the code, from Chapter 7 Section 7.7 and from Appendix
       E. Genuine timestamp displacement needs a dataset with a per-unit cycle index,
       such as C-MAPSS.
    3. DENOMINATORS. The two label-noise arms used different denominators — a
       fraction of ALL rows against a fraction of FAILURE rows — and were plotted on
       one shared axis, a thirty-fold difference at the same x value. Both arms are
       now defined over the number of failure labels corrupted, which is what the
       x-axis states.
    4. CONSERVATION. Label transfer could overwrite a row already positive, so the
       positive count silently drifted. It is now conserved exactly.
    5. SAMPLING ERROR. Every degradation level was a single draw at one seed, with
       about 51 positives in the test split, where one false negative moves recall by
       two points. Each level is now run over several seeds and reported as mean with
       a confidence interval. The injection strength of the class-dependent regime is
       also varied, because an arbitrary strength that removes nearly every failure
       row is partly a restatement of itself.
"""

import argparse
import json
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             confusion_matrix)
from sklearn.model_selection import train_test_split

RANDOM_SEED = 42
N_SEEDS = 10                      # repeats per degradation level
CONTINUOUS = ["Air temperature [K]", "Process temperature [K]",
              "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]"]
TARGET = "Machine failure"
MODE_FLAGS = ["TWF", "HDF", "PWF", "OSF", "RNF"]
# Counts as given in the dataset's own prose description, for comparison with the CSV.
DOC_MODE_COUNTS = {"TWF": 120, "HDF": 115, "PWF": 95, "OSF": 98, "RNF": 5}

# Tier 2 Production-Critical cost model (Chapter 8, Section 8.4 worked logic).
COST_FALSE_NEGATIVE = 120_000.0     # missed failure: downtime, emergency labour, collateral
COST_FALSE_POSITIVE = 2_400.0       # unnecessary intervention: labour, parts, interruption
CYCLES_PER_YEAR = 10_000            # the dataset is treated as one year of production
# The operating point Chapter 8 Section 8.4 derives from exactly these two numbers.
THEORETICAL_THRESHOLD = COST_FALSE_POSITIVE / (COST_FALSE_POSITIVE + COST_FALSE_NEGATIVE)

if tuple(int(p) for p in sklearn.__version__.split(".")[:2]) < (1, 2):
    raise SystemExit(f"scikit-learn >= 1.2 required (found {sklearn.__version__}): "
                     "class_weight on HistGradientBoostingClassifier was added in 1.2.")


# --------------------------------------------------------------------------- data
def load(path):
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    rename = {"Air temperature K": "Air temperature [K]",
              "Process temperature K": "Process temperature [K]",
              "Rotational speed rpm": "Rotational speed [rpm]",
              "Torque Nm": "Torque [Nm]", "Tool wear min": "Tool wear [min]"}
    df = df.rename(columns={k: v for k, v in rename.items() if k in df.columns})
    missing = [c for c in CONTINUOUS + [TARGET] if c not in df.columns]
    if missing:
        raise SystemExit(f"Columns not found: {missing}\nPresent: {list(df.columns)}")
    type_col = "Type" if "Type" in df.columns else None
    X = df[CONTINUOUS].copy()
    if type_col:
        X["quality_variant"] = df[type_col].map({"L": 0, "M": 1, "H": 2}).fillna(0)
    y = df[TARGET].astype(int).to_numpy()
    print(f"      {len(df):,} records, {y.sum()} failures ({y.mean():.2%})")
    return X.astype("float64"), y, df


def failure_mode_audit(df):
    """Flag counts from the CSV against the dataset description's prose counts.

    These do not reconcile, and the discrepancy is the point. The description says
    the tool-wear window is reached 120 times, within which "the tool is replaced 69
    times, and fails 51 times (randomly assigned)" — so 120 is a count of tool-change
    EVENTS, not of tool wear failures. RNF rows commonly carry Machine failure = 0.
    The mode flags do not sum to the failure count.

    A chapter about label quality that quoted the prose counts without checking them
    against the CSV missed a free and very apposite illustration. This function is
    that illustration.
    """
    present = [c for c in MODE_FLAGS if c in df.columns]
    csv_counts = {c: int(df[c].astype(int).sum()) for c in present}
    total_failures = int(df[TARGET].astype(int).sum())
    flag_sum = sum(csv_counts.values())
    rnf_without_failure = (int(((df["RNF"].astype(int) == 1)
                                & (df[TARGET].astype(int) == 0)).sum())
                           if "RNF" in df.columns else None)
    any_flag_no_failure = int(((df[present].astype(int).sum(axis=1) > 0)
                               & (df[TARGET].astype(int) == 0)).sum()) if present else None
    failure_no_flag = int(((df[present].astype(int).sum(axis=1) == 0)
                           & (df[TARGET].astype(int) == 1)).sum()) if present else None
    return {
        "counts_from_csv": csv_counts,
        "counts_from_dataset_description": DOC_MODE_COUNTS,
        "machine_failure_rows": total_failures,
        "sum_of_mode_flags": flag_sum,
        "flags_sum_equals_failures": flag_sum == total_failures,
        "rnf_rows_with_no_machine_failure": rnf_without_failure,
        "rows_with_a_mode_flag_but_no_machine_failure": any_flag_no_failure,
        "rows_with_machine_failure_but_no_mode_flag": failure_no_flag,
        "interpretation": (
            "The description's 120 is the number of tool-change events in the tool-wear "
            "window, of which it says 51 are failures — it is not a TWF count. The "
            "published flags do not reconcile with the documented generating rules, so "
            "the ground truth here is documented but not beyond doubt. That is the "
            "condition Chapter 7 is about."),
    }


def make_splits(X, y, seed=RANDOM_SEED):
    """Stratified 70/15/15. The test set is NEVER degraded.

    Degradation is applied to the training set only, because the question is what
    poor training data does to a model that must face reality — not what happens when
    the evaluation itself is corrupted.

    The validation split does real work: it is where the decision threshold is chosen
    (see `choose_threshold`). An earlier revision built it, printed it and never used
    it, while every cost figure was computed at an arbitrary 0.5.

    A stratified random split is appropriate here, and only here, because AI4I's
    records are independent synthetic product instances with no time ordering. The
    same split on the UCI hydraulic rig data would leak; see Demonstration 4.
    """
    x_tr, x_tmp, y_tr, y_tmp = train_test_split(
        X, y, test_size=0.30, random_state=seed, stratify=y)
    x_va, x_te, y_va, y_te = train_test_split(
        x_tmp, y_tmp, test_size=0.50, random_state=seed, stratify=y_tmp)
    return (x_tr.reset_index(drop=True), y_tr,
            x_va.reset_index(drop=True), y_va,
            x_te.reset_index(drop=True), y_te)


# ------------------------------------------------------------------ degradations
def inject_sensor_noise(X, snr_db, rng):
    """Additive Gaussian noise at a specified signal-to-noise ratio, per channel."""
    out = X.copy()
    for col in CONTINUOUS:
        sig = out[col].to_numpy(dtype="float64")
        power = np.var(sig)
        if power <= 0:
            continue
        noise_power = power / (10 ** (snr_db / 10.0))
        out[col] = sig + rng.normal(0.0, np.sqrt(noise_power), size=len(sig))
    return out


MAX_FAILURE_REMOVAL = 0.80   # cap on the share of failure rows a regime may remove


def inject_missing(X, y, rate, rng, regime="random", failure_share=0.5):
    """Remove observations.

    regime='random'          : missing completely at random.
    regime='class_dependent' : a stated SHARE of the removed rows are failure rows.
                               This is class-dependent missingness: the records that
                               document the event of interest are the ones most often
                               absent. It is the realistic regime and the damaging one.

    `failure_share` is an explicit parameter rather than an arbitrary sampling weight,
    because the strength of the injection drives the size of the effect and an
    unstated strength makes the finding partly a restatement of itself. At
    failure_share = 1.0 every removed row is a failure row, which is the limiting
    case; the study reports a sweep.

    Removal of failure rows is capped at MAX_FAILURE_REMOVAL of those available. On a
    3.4 per cent positive class, an uncapped share of a large removal budget exhausts
    the positive class entirely at moderate rates, and a model with no positives left
    is a degenerate object rather than a measurement. The cap keeps every point on
    the curve a real measurement, and `inject_missing.last` records whether it bound.

    NOTE ON WHAT THIS IS NOT. An earlier revision described this as reproducing
    "historian gap clustering" by dropping rows adjacent to failures. AI4I rows are
    independent product instances in a shuffled frame; adjacent rows are unrelated
    records, and the dataset has no time axis along which a gap could cluster. The
    abstraction here is over WHICH ROWS are affected, not over when.
    """
    n = len(X)
    n_drop = int(rate * n)
    if n_drop <= 0:
        return X.reset_index(drop=True), y
    fail_idx = np.where(y == 1)[0]
    ok_idx = np.where(y == 0)[0]
    cap = int(np.floor(MAX_FAILURE_REMOVAL * len(fail_idx)))
    if regime == "random":
        drop = rng.choice(n, size=n_drop, replace=False)
        inject_missing.last = {"regime": regime, "failure_rows_removed": None,
                              "cap_bound": False}
    else:
        want_fail = min(int(round(n_drop * failure_share)), cap)
        want_ok = min(n_drop - want_fail, len(ok_idx))
        drop = np.concatenate([
            rng.choice(fail_idx, size=want_fail, replace=False),
            rng.choice(ok_idx, size=want_ok, replace=False)]).astype(int)
        inject_missing.last = {
            "regime": regime, "failure_rows_available": int(len(fail_idx)),
            "failure_rows_removed": int(want_fail),
            "cap": int(cap), "cap_bound": bool(want_fail >= cap)}
    keep = np.setdiff1d(np.arange(n), drop)
    return X.iloc[keep].reset_index(drop=True), y[keep]


inject_missing.last = {}


def inject_label_noise(y, failure_rate, rng, mode="flip"):
    """Corrupt labels. BOTH modes are parameterised by the share of FAILURE labels
    corrupted, so the two curves share an x-axis that means the same thing.

    mode='flip'     : a number of labels equal to `failure_rate` x (failure count) is
                      chosen uniformly at random over ALL rows and flipped. On a 3.4
                      per cent positive class almost every flip is 0 -> 1, so this is
                      not symmetric in effect: it floods the positive class with
                      false positives and erodes precision. On AI4I 2020 it does
                      not raise recall; a synthetic fixture suggested it would.
    mode='transfer' : the same number of failure labels is moved to a randomly chosen
                      record that is currently negative. The positive count is
                      conserved exactly: the label still exists, it is attached to the
                      wrong record. This is label transfer between records.
    """
    y = y.copy()
    fail_idx = np.where(y == 1)[0]
    n_corrupt = int(round(failure_rate * len(fail_idx)))
    if n_corrupt <= 0:
        return y
    if mode == "flip":
        n_corrupt = min(n_corrupt, len(y))
        idx = rng.choice(len(y), size=n_corrupt, replace=False)
        y[idx] = 1 - y[idx]
        return y
    n_corrupt = min(n_corrupt, len(fail_idx))
    sources = rng.choice(fail_idx, size=n_corrupt, replace=False)
    negatives = np.setdiff1d(np.where(y == 0)[0], sources)
    if len(negatives) < n_corrupt:
        n_corrupt = len(negatives)
        sources = sources[:n_corrupt]
    targets = rng.choice(negatives, size=n_corrupt, replace=False)
    y[sources] = 0
    y[targets] = 1
    return y


# --------------------------------------------------------------------------- model
def scale(y_te):
    """Scale test-set counts to a full year of production."""
    return CYCLES_PER_YEAR / len(y_te)


def expected_cost(y_true, proba, threshold, scale_factor):
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return (fn * COST_FALSE_NEGATIVE + fp * COST_FALSE_POSITIVE) * scale_factor, \
        (int(tn), int(fp), int(fn), int(tp))


def choose_threshold(y_va, proba_va):
    """Cost-minimising threshold on the VALIDATION split.

    Chapter 8 Section 8.4 derives the theoretical operating point from the cost ratio
    alone: p* = C_fp / (C_fp + C_fn) = 0.0196. That derivation assumes a calibrated
    probability. The empirical minimum over the validation split is reported beside
    it, because the gap between the two IS the calibration error, and the Technical
    Layer requires calibration evidence for any model whose output drives a
    probability-banded escalation (Chapter 2, Section 2.3).
    """
    grid = np.unique(np.concatenate([
        np.linspace(0.001, 0.2, 200), np.linspace(0.2, 0.95, 76),
        [THEORETICAL_THRESHOLD]]))
    sf = scale(y_va)
    costs = [expected_cost(y_va, proba_va, t, sf)[0] for t in grid]
    best = float(grid[int(np.argmin(costs))])
    return best, float(min(costs)), float(THEORETICAL_THRESHOLD)


def fit_eval(x_tr, y_tr, x_va, y_va, x_te, y_te, seed=RANDOM_SEED):
    """Train, choose the operating point on validation, evaluate on test.

    class_weight="balanced" is inverse-frequency class REBALANCING, not the
    cost-sensitive learning of Chapter 7 Section 7.4 — that is what the explicit
    threshold derived from the FN:FP cost ratio does, and it is applied here.
    """
    if y_tr.sum() < 5 or len(np.unique(y_tr)) < 2:
        sf = scale(y_te)
        return {"recall": 0.0, "precision": 0.0, "f1": 0.0, "pr_auc": float(y_te.mean()),
                "brier": None, "threshold": None, "theoretical_threshold": THEORETICAL_THRESHOLD,
                "accuracy": float((y_te == 0).mean()),
                "tn": int((y_te == 0).sum()), "fp": 0, "fn": int(y_te.sum()), "tp": 0,
                "annual_cost": float(y_te.sum() * COST_FALSE_NEGATIVE * sf),
                "degenerate": True}
    clf = HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.08, max_leaf_nodes=31,
        class_weight="balanced", random_state=seed)
    clf.fit(x_tr, y_tr)
    p_va = clf.predict_proba(x_va)[:, 1]
    p_te = clf.predict_proba(x_te)[:, 1]
    thr, va_cost, theo = choose_threshold(y_va, p_va)
    cost, (tn, fp, fn, tp) = expected_cost(y_te, p_te, thr, scale(y_te))
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {"recall": float(rec), "precision": float(prec), "f1": float(f1),
            "pr_auc": float(average_precision_score(y_te, p_te)),
            "brier": float(brier_score_loss(y_va, p_va)),
            "threshold": thr, "validation_cost_at_threshold": va_cost,
            "theoretical_threshold": theo,
            "accuracy": float(((p_te >= thr).astype(int) == y_te).mean()),
            "tn": tn, "fp": fp, "fn": fn, "tp": tp,
            "annual_cost": float(cost), "degenerate": False}


def repeat(fn, seeds):
    """Run a degradation level over several seeds and summarise.

    One draw at one seed is not interpretable at the resolution a degradation curve
    implies: the test split holds about 51 positives, so a single false negative moves
    recall by two points.
    """
    runs = [fn(s) for s in seeds]
    out = {"n_seeds": len(runs), "runs": runs}
    for key in ("recall", "precision", "f1", "pr_auc", "annual_cost", "threshold"):
        vals = [r[key] for r in runs if r.get(key) is not None]
        if not vals:
            out[key], out[f"{key}_sd"], out[f"{key}_ci95"] = None, None, None
            continue
        m, sd = float(np.mean(vals)), float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        out[key] = m
        out[f"{key}_sd"] = sd
        out[f"{key}_ci95"] = 1.96 * sd / np.sqrt(len(vals)) if len(vals) > 1 else 0.0
    return out


# --------------------------------------------------------------------------- study
def run_study(X, y, base_seed=RANDOM_SEED, n_seeds=N_SEEDS):
    seeds = [base_seed + i for i in range(n_seeds)]

    def splits(seed):
        return make_splits(X, y, seed)

    def clean(seed):
        x_tr, y_tr, x_va, y_va, x_te, y_te = splits(seed)
        return fit_eval(x_tr, y_tr, x_va, y_va, x_te, y_te, seed)

    results = {"baseline": repeat(clean, seeds)}
    b = results["baseline"]
    print(f"\n   baseline over {b['n_seeds']} seeds: recall {b['recall']:.4f} "
          f"(+/-{b['recall_ci95']:.4f})  precision {b['precision']:.4f}  "
          f"PR-AUC {b['pr_auc']:.4f}  threshold {b['threshold']:.4f} "
          f"(theoretical {THEORETICAL_THRESHOLD:.4f})  "
          f"modelled annual cost ${b['annual_cost']:,.0f}")

    print("\n   [Step 2] sensor noise")
    results["sensor_noise"] = []
    for snr in [40, 30, 25, 20, 15, 10]:
        def f(seed, snr=snr):
            x_tr, y_tr, x_va, y_va, x_te, y_te = splits(seed)
            rng = np.random.default_rng(seed)
            return fit_eval(inject_sensor_noise(x_tr, snr, rng), y_tr,
                            x_va, y_va, x_te, y_te, seed)
        m = repeat(f, seeds); m["snr_db"] = snr
        results["sensor_noise"].append(m)
        print(f"      SNR {snr:3d} dB   recall {m['recall']:.4f} "
              f"(+/-{m['recall_ci95']:.4f})   PR-AUC {m['pr_auc']:.4f}   "
              f"cost ${m['annual_cost']:>11,.0f}")

    print("\n   [Step 3] missing data: completely at random against class-dependent")
    results["missing"] = []
    for regime in ("random", "class_dependent"):
        for rate in [0.05, 0.10, 0.20, 0.30, 0.40]:
            def f(seed, regime=regime, rate=rate):
                x_tr, y_tr, x_va, y_va, x_te, y_te = splits(seed)
                rng = np.random.default_rng(seed)
                xd, yd = inject_missing(x_tr, y_tr, rate, rng, regime)
                return fit_eval(xd, yd, x_va, y_va, x_te, y_te, seed)
            m = repeat(f, seeds); m.update({"rate": rate, "regime": regime,
                                            "failure_share": None if regime == "random" else 0.5})
            results["missing"].append(m)
            print(f"      {regime:16s} {rate:4.0%}   recall {m['recall']:.4f} "
                  f"(+/-{m['recall_ci95']:.4f})   cost ${m['annual_cost']:>11,.0f}")

    print("\n   [Step 3b] sensitivity to the strength of the class-dependent regime")
    results["missing_strength_sweep"] = []
    for share in [0.0, 0.25, 0.5, 0.75, 1.0]:
        def f(seed, share=share):
            x_tr, y_tr, x_va, y_va, x_te, y_te = splits(seed)
            rng = np.random.default_rng(seed)
            xd, yd = inject_missing(x_tr, y_tr, 0.20, rng, "class_dependent",
                                    failure_share=share)
            out = fit_eval(xd, yd, x_va, y_va, x_te, y_te, seed)
            out["injection"] = dict(inject_missing.last)
            return out
        m = repeat(f, seeds); m.update({"rate": 0.20, "failure_share": share,
                                        "injection": None})
        m["injection"] = m["runs"][0].get("injection")
        results["missing_strength_sweep"].append(m)
        print(f"      failure share {share:4.0%} of removed rows   "
              f"recall {m['recall']:.4f} (+/-{m['recall_ci95']:.4f})")

    print("\n   [Step 4] label noise, both arms over the same denominator")
    results["label_noise"] = []
    for mode in ("flip", "transfer"):
        for rate in [0.05, 0.10, 0.20, 0.35, 0.50]:
            def f(seed, mode=mode, rate=rate):
                x_tr, y_tr, x_va, y_va, x_te, y_te = splits(seed)
                rng = np.random.default_rng(seed)
                return fit_eval(x_tr, inject_label_noise(y_tr, rate, rng, mode),
                                x_va, y_va, x_te, y_te, seed)
            m = repeat(f, seeds); m.update({"failure_label_rate": rate, "mode": mode})
            results["label_noise"].append(m)
            print(f"      {mode:9s} {rate:4.0%} of failure labels   "
                  f"recall {m['recall']:.4f} (+/-{m['recall_ci95']:.4f})   "
                  f"precision {m['precision']:.4f}   cost ${m['annual_cost']:>11,.0f}")

    print("\n   [Step 5] combined degradation at illustrative severity levels")
    # These levels are LABELLED with Chapter 7 Section 7.2 composite scores so the
    # figure can be read against the audit bands. The mapping from a composite score
    # to a degradation level is a hand-written assertion, so this cannot validate the
    # composite: see the note in results.json and Chapter 7, Section 7.2.
    bands = [
        {"composite": 18, "snr": 40, "missing": 0.05, "label": 0.05, "label_mode": "flip"},
        {"composite": 15, "snr": 30, "missing": 0.10, "label": 0.10, "label_mode": "transfer"},
        {"composite": 10, "snr": 20, "missing": 0.25, "label": 0.25, "label_mode": "transfer"},
        {"composite": 5, "snr": 12, "missing": 0.40, "label": 0.50, "label_mode": "transfer"},
    ]
    results["combined"] = []
    for bd in bands:
        def f(seed, bd=bd):
            x_tr, y_tr, x_va, y_va, x_te, y_te = splits(seed)
            rng = np.random.default_rng(seed)
            xd = inject_sensor_noise(x_tr, bd["snr"], rng)
            xd, yd = inject_missing(xd, y_tr, bd["missing"], rng, "class_dependent")
            yd = inject_label_noise(yd, bd["label"], rng, bd["label_mode"])
            return fit_eval(xd, yd, x_va, y_va, x_te, y_te, seed)
        m = repeat(f, seeds); m.update(bd)
        results["combined"].append(m)
        print(f"      composite {bd['composite']:2d}   recall {m['recall']:.4f} "
              f"(+/-{m['recall_ci95']:.4f})   precision {m['precision']:.4f}   "
              f"cost ${m['annual_cost']:>11,.0f}")
    return results


# --------------------------------------------------------------------------- plots
def _band(ax, xs, ms, cis, colour, label):
    ms = np.asarray(ms, dtype="float64"); cis = np.asarray(cis, dtype="float64")
    ax.plot(xs, ms, "o-", color=colour, label=label)
    ax.fill_between(xs, ms - cis, ms + cis, color=colour, alpha=.18)


def plot_curves(results, out_dir):
    base = results["baseline"]

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))
    sn = results["sensor_noise"]
    _band(axes[0], [d["snr_db"] for d in sn], [d["recall"] for d in sn],
          [d["recall_ci95"] for d in sn], "#2E75B6", "failure-class recall")
    axes[0].axhline(base["recall"], ls="--", color="grey", label="clean baseline")
    axes[0].invert_xaxis()
    axes[0].set_xlabel("signal-to-noise ratio (dB)"); axes[0].set_ylabel("failure-class recall")
    axes[0].set_title("Sensor noise"); axes[0].legend(fontsize=8); axes[0].grid(alpha=.3)

    for regime, colour in (("random", "#1D6A72"), ("class_dependent", "#C45911")):
        d = [r for r in results["missing"] if r["regime"] == regime]
        _band(axes[1], [r["rate"] for r in d], [r["recall"] for r in d],
              [r["recall_ci95"] for r in d], colour, regime.replace("_", " "))
    axes[1].axhline(base["recall"], ls="--", color="grey")
    axes[1].set_xlabel("share of training rows removed"); axes[1].set_ylabel("failure-class recall")
    axes[1].set_title("Missing data"); axes[1].legend(fontsize=8); axes[1].grid(alpha=.3)

    for mode, colour in (("flip", "#1D6A72"), ("transfer", "#C45911")):
        d = [r for r in results["label_noise"] if r["mode"] == mode]
        _band(axes[2], [r["failure_label_rate"] for r in d], [r["recall"] for r in d],
              [r["recall_ci95"] for r in d], colour, mode)
    axes[2].axhline(base["recall"], ls="--", color="grey")
    axes[2].set_xlabel("share of FAILURE labels corrupted")
    axes[2].set_ylabel("failure-class recall")
    axes[2].set_title("Label noise (common denominator)")
    axes[2].legend(fontsize=8); axes[2].grid(alpha=.3)

    fig.suptitle("ML Demonstration 5 — failure-class recall under controlled data "
                 f"degradation\nMean of {base['n_seeds']} seeds, shaded 95% confidence "
                 "interval; cost-optimal operating point chosen on validation",
                 fontsize=10)
    fig.tight_layout(); fig.savefig(f"{out_dir}/fig_e1_degradation_curves.png", dpi=150)
    plt.close(fig)

    comb = results["combined"]
    fig, ax1 = plt.subplots(figsize=(8, 4.9))
    comps = [c["composite"] for c in comb]
    _band(ax1, comps, [c["recall"] for c in comb], [c["recall_ci95"] for c in comb],
          "#2E75B6", "failure-class recall")
    ax1.set_xlabel("severity level, labelled with the Chapter 7 Data Audit composite band")
    ax1.set_ylabel("failure-class recall", color="#2E75B6")
    ax1.set_ylim(0, 1.02); ax1.grid(alpha=.3)
    ax2 = ax1.twinx()
    ax2.plot(comps, [c["annual_cost"] / 1e6 for c in comb], "s--", color="#C45911",
             label="modelled annual cost")
    ax2.set_ylabel("modelled annual cost ($m)", color="#C45911")
    for x, lbl in ((5, "Insufficient"), (10, "Exploratory"), (15, "Operational"), (18, "Governed")):
        ax1.annotate(lbl, (x, 0.04), ha="center", fontsize=8, color="grey")
    ax1.set_title("ML Demonstration 5 — severity level against recall and modelled cost\n"
                  "Illustrates the mechanism; it does not calibrate the composite score",
                  fontsize=10)
    fig.tight_layout(); fig.savefig(f"{out_dir}/fig_e2_audit_score_vs_outcome.png", dpi=150)
    plt.close(fig)

    sweep = results["missing_strength_sweep"]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    _band(ax, [s["failure_share"] for s in sweep], [s["recall"] for s in sweep],
          [s["recall_ci95"] for s in sweep], "#C45911", "failure-class recall")
    ax.axhline(base["recall"], ls="--", color="grey", label="clean baseline")
    ax.set_xlabel("share of the removed rows that are failure rows")
    ax.set_ylabel("failure-class recall")
    ax.set_title("ML Demonstration 5 — sensitivity to the strength of class-dependent\n"
                 "missingness, at a fixed 20% removal rate", fontsize=10)
    ax.legend(fontsize=8); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(f"{out_dir}/fig_e3_injection_strength.png", dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(
        description="PM-GOV ML Demonstration 5 — data quality degradation")
    ap.add_argument("--data", default="./data/ai4i2020.csv")
    ap.add_argument("--out-dir", default="./outputs/demo5")
    ap.add_argument("--seed", type=int, default=RANDOM_SEED)
    ap.add_argument("--n-seeds", type=int, default=N_SEEDS,
                    help="repeats per degradation level; the figure plots mean and 95% CI")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    print("[1/4] loading AI4I 2020")
    X, y, df = load(args.data)
    audit = failure_mode_audit(df)
    print(f"      mode flags from the CSV: {audit['counts_from_csv']}")
    print(f"      mode counts in the description: {audit['counts_from_dataset_description']}")
    print(f"      flags sum to {audit['sum_of_mode_flags']} against "
          f"{audit['machine_failure_rows']} Machine failure rows — "
          f"{'reconciles' if audit['flags_sum_equals_failures'] else 'DOES NOT RECONCILE'}")
    x_tr, y_tr, x_va, y_va, x_te, y_te = make_splits(X, y, args.seed)
    print(f"      train {len(x_tr):,} ({y_tr.sum()} failures) | "
          f"validation {len(x_va):,} ({y_va.sum()} failures) | "
          f"test {len(x_te):,} ({y_te.sum()} failures)")
    print(f"      a 'never predict failure' classifier scores "
          f"{(y_te == 0).mean():.2%} accuracy and detects nothing")
    print(f"      Chapter 8 Section 8.4 operating point from the cost ratio "
          f"{COST_FALSE_NEGATIVE / COST_FALSE_POSITIVE:.0f}:1 is "
          f"p* = {THEORETICAL_THRESHOLD:.4f}")

    print(f"\n[2/4] running degradation study over {args.n_seeds} seeds per level")
    results = run_study(X, y, args.seed, args.n_seeds)

    print("\n[3/4] writing figures")
    plot_curves(results, args.out_dir)

    print("[4/4] writing results")
    out = {
        "demonstration": "PM-GOV ML Demonstration 5 — data quality degradation study",
        "dataset": {"name": "AI4I 2020 Predictive Maintenance Dataset",
                    "doi": "10.24432/C5HS5C", "licence": "CC BY 4.0",
                    "records": int(len(X)), "failures": int(y.sum()),
                    "failure_rate": float(y.mean()),
                    "no_time_axis": "UDI is a row index; the records are independent "
                                    "synthetic product instances with no timestamp and no "
                                    "process-cycle ordering",
                    "failure_mode_audit": audit},
        "cost_model": {"false_negative": COST_FALSE_NEGATIVE,
                       "false_positive": COST_FALSE_POSITIVE,
                       "ratio": COST_FALSE_NEGATIVE / COST_FALSE_POSITIVE,
                       "cycles_per_year": CYCLES_PER_YEAR,
                       "theoretical_threshold": THEORETICAL_THRESHOLD,
                       "threshold_selection": "cost-minimising on the validation split, "
                                              "applied unchanged to the test split",
                       "basis": "Chapter 8 Section 8.4 Tier 2 worked logic"},
        "method": {"repeats_per_level": args.n_seeds,
                   "class_weight": "inverse-frequency class rebalancing; the cost-sensitive "
                                   "element is the explicit threshold derived from the FN:FP "
                                   "ratio, not the loss weighting",
                   "threshold_free_metric": "PR-AUC, reported so that loss of information "
                                            "can be separated from movement of the operating "
                                            "point",
                   "calibration": "Brier score on the validation split"},
        "results": results,
        "pmgov": {
            "conclusion": "Class-dependent missingness — where the records documenting the "
                          "event of interest are the ones most often absent — is far more "
                          "damaging than missingness completely at random at the same rate, "
                          "and most of the damage is done by the first 10 per cent of rows. "
                          "Sensor noise costs precision and PR-AUC well before it costs "
                          "recall at a cost-optimal threshold. Both label defects erode "
                          "precision and raise modelled cost; transfer of a label to the "
                          "wrong record is the more expensive of the two from 20 per cent of "
                          "failure labels upward. An earlier revision, written from a run on "
                          "a synthetic fixture, said that random flipping can RAISE measured "
                          "recall. On AI4I 2020 it does not: recall is unchanged at low rates "
                          "and slightly lower at high ones.",
            "what_this_establishes": "The MECHANISM by which each defect propagates to "
                                     "failure-class recall and to modelled cost, on this "
                                     "dataset, at this class ratio.",
            "what_this_does_not_establish": "It does not calibrate the Chapter 7 Section 7.2 "
                                            "composite score. The mapping from a composite "
                                            "band to a degradation level is a hand-written "
                                            "assertion in this script; measuring recall at "
                                            "those levels cannot validate the mapping. "
                                            "Chapter 7, Section 7.2's PROVISIONAL HEURISTIC "
                                            "box states this, and it governs.",
            "audit_rubric_link": "Chapter 7, Section 7.2 — the severity levels are LABELLED "
                                 "with the composite bands for readability only.",
        },
        "environment": {"scikit_learn": sklearn.__version__,
                        "scikit_learn_floor": "1.2 (class_weight on "
                                              "HistGradientBoostingClassifier)"},
        "seed": args.seed,
    }
    with open(f"{args.out_dir}/results.json", "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"\nDone. Artefacts in {args.out_dir}")


if __name__ == "__main__":
    main()
