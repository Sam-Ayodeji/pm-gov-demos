"""
PM-GOV Framework — ML Demonstration 2
Convolutional bearing fault classifier on the CWRU Bearing Data Center dataset.

Referenced in Chapter 5 (Section 5.2); documented in Appendix B.
Its trained model is the input to ML Demonstration 3 (Appendix C).

DATASET
    Case Western Reserve University Bearing Data Center.
    https://engineering.case.edu/bearingdatacenter
    Download the 12 kHz drive-end .mat files for the four health states and place
    them in ./data/cwru/ . The loader below reads whatever .mat files it finds and
    assigns a class from the filename, so the exact file selection is configurable.

    Four classes used here, the standard four-way CWRU benchmark:
        0  normal          (healthy baseline)
        1  inner_race      (inner race defect)
        2  outer_race      (outer race defect)
        3  ball            (rolling element defect)

REQUIREMENTS
    python>=3.9  numpy  scipy  scikit-learn  matplotlib  tensorflow>=2.12

RUN
    python demo2_cnn_cwru.py --data-dir ./data/cwru --epochs 50

PM-GOV NOTE
    The governance output of this demonstration is NOT the headline accuracy, which
    is high and uninformative. It is the per-class recall on the fault classes and
    the confusion structure between them (Chapter 7, Section 7.1).

CORRECTION NOTICE (Revision 3)
    Four defects were corrected after technical review. See Appendix H.7.

    1. The physics-validation plot overlaid BPFO and BPFI on a RAW FFT spectrum.
       Early-stage localised rolling-element damage does not produce a discrete line
       at the defect frequency in the raw acceleration spectrum: the impacts are
       short, broadband and low in energy, and they appear as amplitude modulation of
       a high-frequency structural resonance. Recovering the defect frequency needs
       band-pass filtering around that resonance followed by envelope demodulation
       (Chapter 7, Section 7.3; Randall and Antoni, 2011). A squared-envelope
       spectrum on a long record is now computed alongside the raw spectrum, and only
       the envelope plot carries the defect-frequency markers.
    2. BSF was returned at half CWRU's tabulated ball value. Both are now returned
       and named: BSF (ball spin) and BDF (ball defect = 2 x BSF, which is what the
       CWRU multiplier table lists).
    3. split_by_recording() raised ValueError for 16-23 recordings, and the model
       card asserted a by-recording split and a Tier 2 pass even when the fallback
       segment-level split had fired. The guard now accounts for the test fraction,
       the split mode is recorded, and the gate returns null on the fallback path.
    4. A cross-condition hold-out is run when the load condition is derivable from
       the filenames, because in-distribution CWRU performance is evidence of nothing
       about transfer.

CORRECTION NOTICE (Revision 4, first run on the real CWRU archive)
    5. The four healthy baselines are 48 kHz recordings; the 12 kHz drive-end fault
       files are not. Mixed, they are separable on sampling rate alone. The loader now
       reads a _48k tag and decimates to the common rate (see prepare_data.py for the
       evidence that the baselines are 48 kHz).
    6. 99.mat carries recording 98 as well as its own; the loader took the first array
       and so loaded recording 98 twice. It now takes the highest-numbered one.
    7. A by-recording split still puts the same physical bearing on both sides, because
       each fault type and diameter is one bearing recorded at four loads. An
       unseen-bearing hold-out is now run and written to the model card.
    8. The split could leave a class out of the test set (the four healthy recordings,
       on real data). It now draws class by class, at least one recording per part.
"""

import argparse
import glob
import json
import os
import re

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.io import loadmat
from sklearn.metrics import (classification_report, confusion_matrix,
                             precision_recall_fscore_support)
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

RANDOM_SEED = 42
WINDOW = 1024            # samples per segment, ~85 ms at 12 kHz
STRIDE = 512             # 50% overlap between consecutive training windows
SAMPLE_RATE = 12_000     # Hz, CWRU drive-end standard rate for the files used here.
                         # The CWRU archive also contains 48 kHz drive-end recordings.
                         # A 48 kHz file read at 12 kHz gets a time axis and a frequency
                         # axis that are both wrong by a factor of four, silently, so the
                         # rate is an explicit argument and mixed rates are refused.
ENVELOPE_RECORD = 8192   # samples used for the envelope spectrum: ~1.5 Hz resolution,
                         # enough to separate BPFO (107.4 Hz) from BPFI (162.2 Hz)

CLASS_NAMES = ["normal", "inner_race", "outer_race", "ball"]
CLASS_PATTERNS = {
    "normal": r"(normal|^n_?\d|baseline)",
    "inner_race": r"(inner|^ir\d)",
    "outer_race": r"(outer|^or\d)",
    "ball": r"(^b\d|ball)",
}
# PM-GOV Tier 2 Production-Critical validation thresholds (Chapter 4, Figure 4.2).
# NOTE on what these are: Figure 4.2's "false positive rate" is the FALSE DISCOVERY
# rate, 1 - precision, not FP/(FP+TN). Under the FP/(FP+TN) reading the three Tier 2
# criteria are jointly unsatisfiable at maintenance class ratios. See Chapter 4.
TIER2_MIN_RECALL = 0.98            # equivalently, false negative rate <= 2%: one
                                   # constraint, stated once, not two
TIER2_MIN_FAULT_PRECISION = 0.95   # alarms must be mostly real, or the Operational Layer drowns
TIER2_MIN_HEALTHY_RECALL = 0.95    # the healthy class must not be sacrificed to buy fault recall


# --------------------------------------------------------------------------- data
def class_from_filename(path):
    stem = os.path.basename(path).lower()
    for idx, name in enumerate(CLASS_NAMES):
        if re.search(CLASS_PATTERNS[name], stem):
            return idx
    return None


def load_from_filename(path, pattern=r"_(\d)(?:hp)?(?:_\d+k)?(?:\.mat)?$"):
    """Extract a load-condition tag from the filename, or None.

    CWRU files are commonly named with the motor load in horsepower, as in
    IR007_1.mat or OR014@6_3.mat. A tag is only used for the cross-condition
    hold-out; when it cannot be read, that experiment is skipped and the model card
    records that it was not run, rather than implying it was.
    """
    m = re.search(pattern, os.path.basename(path).lower().replace(".mat", "") + ".mat")
    return m.group(1) if m else None


def rate_from_filename(path, default=SAMPLE_RATE):
    """Sampling rate in Hz from a trailing _48k / _12k tag, else the stated default.

    The four CWRU healthy baselines are 48 kHz recordings while the drive-end fault
    files used here are 12 kHz. Nothing in the .mat file says so. prepare_data.py names
    them *_48k.mat, and load_dataset() low-pass filters and decimates them to 12 kHz.
    """
    m = re.search(r"_(\d+)k(?:\.mat)?$", os.path.basename(path).lower())
    return int(m.group(1)) * 1000 if m else default


def to_common_rate(sig, rate, target):
    """Anti-aliased decimation by an integer factor; anything else is refused."""
    if rate == target:
        return sig
    if rate % target:
        raise ValueError(f"cannot bring {rate} Hz to {target} Hz by integer decimation")
    from scipy.signal import resample_poly
    return resample_poly(sig, 1, rate // target)


def bearing_from_filename(path):
    """Fault diameter in thousandths of an inch (007, 014, 021), or None.

    In CWRU each fault type and diameter is ONE physical bearing, recorded at four
    motor loads. The diameter therefore identifies the bearing.
    """
    m = re.search(r"(?:^ir|^b|^or)(\d{3})", os.path.basename(path).lower())
    return m.group(1) if m else None


def extract_signal(mat):
    """CWRU .mat files name their arrays X097_DE_time, X105_DE_time and so on.

    Returns (signal, channel). The channel is returned rather than silently absorbed,
    because mixing drive-end and fan-end recordings in one training set lets the model
    learn SENSOR CHANNEL instead of fault: a drive-end baseline against a fan-end
    fault file is separable on transfer path alone. main() refuses a mixed set.
    """
    de = [k for k in mat if k.endswith("_DE_time")]
    fe = [k for k in mat if k.endswith("_FE_time")]
    # 99.mat holds recording 98 as well as its own. Taking the first array would put
    # recording 98 in the dataset twice, so the highest-numbered array is used.
    de, fe = sorted(de), sorted(fe)
    if de:
        return np.asarray(mat[de[-1]]).ravel().astype("float64"), "DE"
    if fe:
        return np.asarray(mat[fe[-1]]).ravel().astype("float64"), "FE"
    raise ValueError("no _DE_time or _FE_time array found in file")


def segment(signal, window=WINDOW, stride=STRIDE):
    n = (len(signal) - window) // stride + 1
    if n <= 0:
        return np.empty((0, window))
    idx = np.arange(window)[None, :] + stride * np.arange(n)[:, None]
    return signal[idx]


def load_dataset(data_dir, sample_rate=SAMPLE_RATE):
    """Returns X, y, groups, meta.

    `groups` matters: segments from the same recording are not independent, so the
    train/test split is made BY RECORDING, not by segment. Splitting by segment
    leaks overlapping windows across the split and inflates accuracy by several
    points — the signal-processing analogue of the leakage warning in Chapter 7.

    `meta` carries, per recording: the file, the class, the sensor channel, the load
    tag, and a long raw excerpt used for the envelope spectrum.
    """
    files = sorted(glob.glob(os.path.join(data_dir, "**", "*.mat"), recursive=True))
    if not files:
        raise SystemExit(f"No .mat files found under {data_dir}")
    X, y, groups, meta = [], [], [], []
    for path in files:
        label = class_from_filename(path)
        if label is None:
            print(f"      skipping unclassifiable file: {os.path.basename(path)}")
            continue
        try:
            sig, channel = extract_signal(loadmat(path))
            rate = rate_from_filename(path, default=sample_rate)
            sig = to_common_rate(sig, rate, sample_rate)
        except Exception as exc:                      # noqa: BLE001
            print(f"      skipping {os.path.basename(path)}: {exc}")
            continue
        seg = segment(sig)
        if len(seg) == 0:
            continue
        gi = len(meta)
        X.append(seg)
        y.append(np.full(len(seg), label, dtype="int64"))
        groups.append(np.full(len(seg), gi, dtype="int64"))
        meta.append({"group": gi, "file": os.path.basename(path), "label": label,
                     "channel": channel, "load": load_from_filename(path),
                     "original_rate_hz": rate, "bearing": bearing_from_filename(path),
                     "n_segments": int(len(seg)),
                     "raw": sig[:ENVELOPE_RECORD].copy()})
        print(f"      {os.path.basename(path):30s} -> {CLASS_NAMES[label]:11s} "
              f"{len(seg):5d} segments  [{channel}"
              f"{', load ' + meta[-1]['load'] if meta[-1]['load'] else ''}]")
    return (np.vstack(X).astype("float32"), np.concatenate(y),
            np.concatenate(groups), meta)


def normalise_per_segment(X):
    """Per-segment z-scoring, and what it costs.

    Standardising each window independently removes absolute amplitude, forcing the
    network to learn spectral SHAPE rather than loudness. That buys robustness to
    channel gain, accelerometer sensitivity and mounting differences.

    It is not what makes a model generalise across load conditions, and an earlier
    revision said so wrongly. CWRU's load conditions come with different shaft speeds
    (1,797 / 1,772 / 1,750 / 1,730 rpm), which shift BPFO, BPFI, BSF and FTF
    proportionally. Z-scoring does nothing about a frequency shift. ORDER TRACKING —
    resampling onto shaft angle rather than time — or speed-conditioned features are
    what address it (Chapter 7, Section 7.3), and this demonstration does not use them.

    The cost is explicit: overall vibration level, whether broadband RMS or velocity
    RMS against an ISO 20816 zone, is one of the most-used severity indicators in
    rotating-machinery practice and is genuinely diagnostic of damage progression.
    Per-segment z-scoring discards it entirely. Severity assessment is therefore OUT
    OF SCOPE for this classifier and must come from a separately trended broadband
    level. The un-normalised RMS and kurtosis of each segment are recorded alongside
    the prediction so that a trend is at least available to the Operational Layer.
    """
    mu = X.mean(axis=1, keepdims=True)
    sd = X.std(axis=1, keepdims=True)
    sd[sd == 0] = 1.0
    return (X - mu) / sd


def severity_side_channel(X):
    """Broadband RMS and kurtosis per segment, before normalisation.

    Not an input to the classifier. This is the severity information per-segment
    z-scoring destroys, kept so that the Operational Layer can trend it.
    """
    rms = np.sqrt((X.astype("float64") ** 2).mean(axis=1))
    mu = X.mean(axis=1, keepdims=True)
    sd = X.std(axis=1, keepdims=True); sd[sd == 0] = 1.0
    kurt = (((X - mu) / sd) ** 4).mean(axis=1)
    return rms, kurt


def split_by_recording(X, y, groups, test_size=0.15, val_size=0.15, seed=RANDOM_SEED):
    """Returns (train_mask, val_mask, test_mask, split_mode).

    Recordings are drawn class by class, with at least one recording of EVERY class in
    each part. Stratifying across the pooled recordings is not enough: CWRU has 4
    healthy recordings against 12 of each fault, and a pooled 15 per cent draw can leave
    the healthy class out of the test set altogether, which makes the healthy-recall
    floor of the gate unassessable. That is what happened on the first real run.

    split_mode is "by_recording" or "by_segment_fallback" and is recorded in the model
    card. A gate that can pass on a leaky split is not a gate, so the caller refuses
    to report a Tier 2 verdict on the fallback path.
    """
    uniq = np.unique(groups)
    label = np.array([y[groups == g][0] for g in uniq])
    counts = {int(c): int((label == c).sum()) for c in np.unique(label)}

    if min(counts.values()) < 3:
        short = {CLASS_NAMES[c]: n for c, n in counts.items() if n < 3}
        print(f"      WARNING: too few recordings to split by recording: {short}; every "
              "class needs at least 3.")
        print("      Falling back to a stratified split BY SEGMENT. Overlapping windows")
        print("      from the same recording will appear on both sides of the split, so")
        print("      the reported metrics are OPTIMISTIC and must not be used as")
        print("      validation evidence under the PM-GOV Technical Layer. The Tier 2")
        print("      gate is reported as NOT ASSESSABLE, not as a pass.")
        idx = np.arange(len(y))
        tr_i, te_i = train_test_split(idx, test_size=test_size, random_state=seed, stratify=y)
        tr_i, va_i = train_test_split(tr_i, test_size=val_size / (1 - test_size),
                                      random_state=seed, stratify=y[tr_i])
        mask = lambda ii: np.isin(idx, ii)                                # noqa: E731
        return mask(tr_i), mask(va_i), mask(te_i), "by_segment_fallback"

    rng = np.random.default_rng(seed)
    parts = {"train": [], "val": [], "test": []}
    for c, n in counts.items():
        order = rng.permutation(uniq[label == c])
        n_te, n_va = max(1, round(test_size * n)), max(1, round(val_size * n))
        parts["test"].extend(order[:n_te])
        parts["val"].extend(order[n_te:n_te + n_va])
        parts["train"].extend(order[n_te + n_va:])
    m = lambda k: np.isin(groups, parts[k])                               # noqa: E731
    return m("train"), m("val"), m("test"), "by_recording"


# --------------------------------------------------------------------------- model
def build_model(window=WINDOW, n_classes=len(CLASS_NAMES), seed=RANDOM_SEED):
    from tensorflow import keras
    from tensorflow.keras import layers

    keras.utils.set_random_seed(seed)
    model = keras.Sequential([
        layers.Input(shape=(window, 1)),
        layers.Conv1D(64, 16, strides=2, padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling1D(2),

        layers.Conv1D(128, 8, padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling1D(2),

        layers.Conv1D(256, 4, padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.GlobalAveragePooling1D(),

        layers.Dense(128, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(n_classes, activation="softmax"),
    ], name="pmgov_cwru_cnn")
    model.compile(optimizer=keras.optimizers.Adam(1e-3),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


# --------------------------------------------------------------------------- analysis
def bearing_fault_frequencies(rpm=1797, n_balls=9, ball_d=0.3126, pitch_d=1.537, contact_angle=0.0):
    """Characteristic defect frequencies for the CWRU SKF 6205 drive-end bearing.

    These are computed from geometry, not learned. Comparing them against where the
    network actually attends is how an engineer validates that the model has learned
    fault physics rather than a dataset artefact (Chapter 8, Section 8.2).
    """
    fr = rpm / 60.0
    ratio = (ball_d / pitch_d) * np.cos(contact_angle)
    bsf = (pitch_d / (2 * ball_d)) * fr * (1 - ratio ** 2)
    return {
        "shaft_hz": fr,
        "BPFO": (n_balls / 2) * fr * (1 - ratio),
        "BPFI": (n_balls / 2) * fr * (1 + ratio),
        # BSF is the ball SPIN frequency: the rate at which a ball rotates about its
        # own axis. BDF is the ball DEFECT frequency, which is twice that, because a
        # defect on a ball contacts both races once per ball revolution. CWRU's own
        # multiplier table lists the defect value (4.7135 x f_r = 141.2 Hz at
        # 1,797 rpm), not the spin value, so both are returned and named. An earlier
        # revision returned the spin frequency under the label CWRU uses for the
        # defect frequency, which read as an error to anyone cross-checking.
        "BSF": bsf,
        "BDF": 2.0 * bsf,
        "FTF": 0.5 * fr * (1 - ratio),
    }


def squared_envelope_spectrum(signal, fs=SAMPLE_RATE, band=(2000.0, 6000.0)):
    """Squared-envelope spectrum of a band-passed signal — the correct early-defect tool.

    A localised race or ball defect produces a train of short, broadband, low-energy
    impacts. Those impacts excite one or more high-frequency structural resonances,
    typically 2-10 kHz, and the defect frequency appears as the MODULATION rate of
    that resonance, not as a line in the raw acceleration spectrum. Recovering it
    requires band-pass filtering around the resonance followed by envelope
    demodulation (Chapter 7, Section 7.3; Randall and Antoni, 2011).

    Implemented without scipy.signal so the dependency set stays as documented: the
    band-pass is applied in the frequency domain, and the analytic signal is formed by
    zeroing the negative-frequency half, which is the definition of the Hilbert
    transform. The band is selected by spectral kurtosis over candidate bands, which
    is the standard way to find the resonance that carries the impacts.
    """
    x = np.asarray(signal, dtype="float64")
    x = x - x.mean()
    n = len(x)
    X = np.fft.fft(x)
    freqs = np.fft.fftfreq(n, d=1 / fs)
    mask = (np.abs(freqs) >= band[0]) & (np.abs(freqs) <= band[1])
    Xb = np.where(mask, X, 0.0)
    # Analytic signal of the band-passed record: keep only positive frequencies.
    Xa = Xb.copy()
    Xa[freqs < 0] = 0.0
    analytic = np.fft.ifft(2.0 * Xa)
    env = np.abs(analytic) ** 2                      # squared envelope
    env = env - env.mean()
    spec = np.abs(np.fft.rfft(env)) / n
    efreqs = np.fft.rfftfreq(n, d=1 / fs)
    return efreqs, spec


def select_resonance_band(signal, fs=SAMPLE_RATE, n_bands=8, lo=1000.0, hi=6000.0):
    """Pick the band whose envelope is most impulsive, by spectral kurtosis.

    This is the kurtogram idea at its coarsest: split the spectrum into candidate
    bands, band-pass into each, and keep the one whose time-domain envelope has the
    highest kurtosis, because impulsive modulation is what a defect produces.
    """
    edges = np.linspace(lo, min(hi, fs / 2 - 1), n_bands + 1)
    x = np.asarray(signal, dtype="float64")
    x = x - x.mean()
    X = np.fft.fft(x)
    f = np.fft.fftfreq(len(x), d=1 / fs)
    best, best_k = (float(edges[0]), float(edges[-1])), -np.inf
    for i in range(n_bands):
        b = (float(edges[i]), float(edges[i + 1]))
        Xa = np.where((np.abs(f) >= b[0]) & (np.abs(f) <= b[1]), X, 0.0)
        Xa[f < 0] = 0.0
        env = np.abs(np.fft.ifft(2.0 * Xa))
        sd = env.std() or 1.0
        k = (((env - env.mean()) / sd) ** 4).mean()
        if np.isfinite(k) and k > best_k:
            best_k, best = k, b
    return best, float(best_k)


def plot_class_signals(X, y, path):
    fig, axes = plt.subplots(len(CLASS_NAMES), 1, figsize=(9, 8), sharex=True)
    t = np.arange(WINDOW) / SAMPLE_RATE * 1000
    for i, ax in enumerate(axes):
        sel = np.where(y == i)[0]
        if len(sel) == 0:
            continue
        ax.plot(t, X[sel[0]], linewidth=.7)
        ax.set_ylabel(CLASS_NAMES[i], fontsize=9)
        ax.grid(alpha=.3)
    axes[-1].set_xlabel("time (ms)")
    axes[0].set_title("ML Demonstration 2, Step 1 — raw vibration by health state")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_class_spectra(X, y, path):
    """Raw mean FFT spectrum by health state. NO defect-frequency markers.

    The raw spectrum is shown because it is what most practitioners look at first, and
    because seeing that the defect frequency is NOT visible here is the point. Markers
    belong on the envelope spectrum, not on this plot (Chapter 7, Section 7.3).
    """
    fig, axes = plt.subplots(len(CLASS_NAMES), 1, figsize=(9, 8), sharex=True)
    freqs = np.fft.rfftfreq(WINDOW, d=1 / SAMPLE_RATE)
    for i, ax in enumerate(axes):
        sel = np.where(y == i)[0]
        if len(sel) == 0:
            continue
        spec = np.abs(np.fft.rfft(X[sel[:40]], axis=1)).mean(axis=0)
        ax.semilogy(freqs, spec, linewidth=.8)
        ax.set_ylabel(CLASS_NAMES[i], fontsize=9)
        ax.grid(alpha=.3)
    axes[-1].set_xlabel("frequency (Hz)")
    axes[0].set_title("ML Demonstration 2, Step 2a — mean raw FFT spectrum by health "
                      "state\nDefect frequencies are NOT expected to appear as lines "
                      "here at the precursor stage", fontsize=10)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_envelope_spectra(meta, path, fault_freqs, fs=SAMPLE_RATE):
    """Squared-envelope spectrum per health state, with the defect-frequency markers.

    This is the plot that can support the claim "the frequency-domain representation
    carries diagnostic information". Resolution is fs/N with N = ENVELOPE_RECORD,
    about 1.5 Hz at 8,192 samples, which separates BPFO (107.4 Hz) from BPFI
    (162.2 Hz); the 11.72 Hz bins of a 1,024-sample window put them 4.7 bins apart
    with no resolvable sidebands and cannot.
    """
    fig, axes = plt.subplots(len(CLASS_NAMES), 1, figsize=(9, 8.5), sharex=True)
    chosen = {}
    for i, ax in enumerate(axes):
        recs = [m for m in meta if m["label"] == i and len(m["raw"]) >= 1024]
        if not recs:
            continue
        sig = recs[0]["raw"]
        band, kurt = select_resonance_band(sig, fs=fs)
        f, spec = squared_envelope_spectrum(sig, fs=fs, band=band)
        keep = f <= 600.0
        ax.plot(f[keep], spec[keep], linewidth=.8, color="#1F4E79")
        ax.set_ylabel(CLASS_NAMES[i], fontsize=9)
        ax.grid(alpha=.3)
        ax.text(.99, .88, f"band {band[0]:.0f}-{band[1]:.0f} Hz, "
                          f"envelope kurtosis {kurt:.1f}",
                transform=ax.transAxes, ha="right", fontsize=7, color="#555555")
        for name, col in (("BPFO", "crimson"), ("BPFI", "darkgreen"), ("BDF", "purple")):
            fv = fault_freqs.get(name)
            if fv and fv <= 600.0:
                ax.axvline(fv, color=col, alpha=.6, linestyle="--", linewidth=.9)
        chosen[CLASS_NAMES[i]] = {"band_hz": list(band), "envelope_kurtosis": float(kurt),
                                  "record_samples": int(len(sig)),
                                  "resolution_hz": float(fs / len(sig))}
    axes[-1].set_xlabel("envelope frequency (Hz) — dashed: BPFO (red), BPFI (green), "
                        "BDF (purple)")
    axes[0].set_title("ML Demonstration 2, Step 2b — squared-envelope spectrum by health "
                      "state\nBand selected by envelope kurtosis; this is where defect "
                      "frequencies appear", fontsize=10)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
    return chosen


def plot_confusion(cm, path):
    fig, ax = plt.subplots(figsize=(6, 5.2))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(CLASS_NAMES)), CLASS_NAMES, rotation=30, ha="right")
    ax.set_yticks(range(len(CLASS_NAMES)), CLASS_NAMES)
    ax.set_xlabel("predicted"); ax.set_ylabel("actual")
    ax.set_title("ML Demonstration 2, Step 5 — confusion matrix")
    thresh = cm.max() / 2
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, f"{cm[i, j]:d}", ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black", fontsize=10)
    fig.colorbar(im, ax=ax, shrink=.85)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def tier2_assessment(y_true, y_pred):
    """PM-GOV Technical Layer gate: does this model meet Tier 2 deployment criteria?

    The gate checks BOTH directions deliberately. A recall-only gate is passed by a
    model that classifies almost everything as a fault: its fault recall is perfect
    and it is operationally useless, because it floods the Operational Layer with
    false alarms and produces exactly the alert fatigue of Chapter 8, Section 8.1.
    The healthy-class recall floor is therefore part of the gate, not a nicety.

    Note that a recall floor and a false-negative-rate ceiling are the SAME
    constraint, since fn_rate = 1 - recall. An earlier revision checked both in one
    `and` chain, which made the gate look as though it tested more than it does. The
    false-negative rate is reported, because it is the quantity Figure 4.2 tabulates,
    but it is not checked twice.
    """
    prec, rec, f1, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=range(len(CLASS_NAMES)), zero_division=0)
    rows, passes = [], True
    for i, name in enumerate(CLASS_NAMES):
        is_fault = name != "normal"
        fn_rate = 1.0 - rec[i]
        if is_fault:
            # Miss rate bounded AND alarms must be mostly real. Precision is the
            # operative false-alarm constraint: Figure 4.2's "false positive rate" is
            # the false DISCOVERY rate, 1 - precision.
            ok = (rec[i] >= TIER2_MIN_RECALL
                  and prec[i] >= TIER2_MIN_FAULT_PRECISION)
            reason = ("ok" if ok else
                      f"recall {rec[i]:.3f} (>= {TIER2_MIN_RECALL}) / "
                      f"precision {prec[i]:.3f} (>= {TIER2_MIN_FAULT_PRECISION})")
        else:
            # The healthy class must not be sacrificed to buy fault recall.
            ok = rec[i] >= TIER2_MIN_HEALTHY_RECALL
            reason = ("ok" if ok else
                      f"healthy recall {rec[i]:.3f} (>= {TIER2_MIN_HEALTHY_RECALL}) — "
                      f"model over-predicts faults; expect alert fatigue")
        passes = passes and ok
        rows.append({"class": name, "support": int(sup[i]),
                     "precision": float(prec[i]), "recall": float(rec[i]),
                     "f1": float(f1[i]), "false_negative_rate": float(fn_rate),
                     "tier2_pass": bool(ok), "assessment": reason})
    return rows, passes


def cross_load_experiment(X, y, meta, groups, class_weight, epochs=30, batch_size=64,
                          skip=False):
    """Train on the lower load conditions, test on the higher ones.

    In-distribution performance on CWRU is high for almost any architecture and is
    evidence of nothing about transfer. CWRU's load conditions also come with
    different shaft speeds (1,797 / 1,772 / 1,750 / 1,730 rpm), which shift every
    defect frequency, so this hold-out is partly a speed-invariance test — and
    per-segment z-scoring does nothing to help with that. A visible drop here is the
    expected and honest result, and it is what makes the Technical Layer argument of
    Chapter 5 evidential rather than asserted.
    """
    if skip:
        return {"status": "skipped by --no-cross-load"}
    loads = sorted({m["load"] for m in meta if m["load"] is not None})
    if len(loads) < 2:
        return {"status": "NOT RUN — load condition is not derivable from the filenames, "
                          "so no cross-condition claim is made",
                "loads_found": loads}
    cut = len(loads) // 2 or 1
    train_loads, test_loads = set(loads[:cut]), set(loads[cut:])
    tr_groups = [m["group"] for m in meta if m["load"] in train_loads]
    te_groups = [m["group"] for m in meta if m["load"] in test_loads]
    m_tr, m_te = np.isin(groups, tr_groups), np.isin(groups, te_groups)
    if len(np.unique(y[m_tr])) < len(CLASS_NAMES) or len(np.unique(y[m_te])) < len(CLASS_NAMES):
        return {"status": "NOT RUN — the load split does not contain every class on both "
                          "sides, so the comparison would not be interpretable",
                "train_loads": sorted(train_loads), "test_loads": sorted(test_loads)}
    Xn = normalise_per_segment(X)[..., None]
    model = build_model(window=X.shape[1])
    from tensorflow import keras
    cb = [keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=8,
                                        restore_best_weights=True)]
    # A held-out slice of the TRAINING loads is used for early stopping, so the
    # held-out loads are never seen during fitting.
    n = int(m_tr.sum()); perm = np.random.default_rng(RANDOM_SEED).permutation(n)
    v = perm[: max(1, n // 8)]; t = perm[max(1, n // 8):]
    xt, yt = Xn[m_tr][t], y[m_tr][t]
    xv, yv = Xn[m_tr][v], y[m_tr][v]
    model.fit(xt, yt, validation_data=(xv, yv), epochs=min(epochs, 40),
              batch_size=batch_size, callbacks=cb, class_weight=class_weight, verbose=0)
    rec_in = precision_recall_fscore_support(
        yv, model.predict(xv, verbose=0).argmax(1),
        labels=range(len(CLASS_NAMES)), zero_division=0)[1]
    rec_out = precision_recall_fscore_support(
        y[m_te], model.predict(Xn[m_te], verbose=0).argmax(1),
        labels=range(len(CLASS_NAMES)), zero_division=0)[1]
    return {
        "status": "RUN",
        "train_loads": sorted(train_loads), "held_out_loads": sorted(test_loads),
        "macro_recall_in_dist": float(np.mean(rec_in)),
        "macro_recall_held_out": float(np.mean(rec_out)),
        "per_class_recall_in_dist": {CLASS_NAMES[i]: float(rec_in[i])
                                     for i in range(len(CLASS_NAMES))},
        "per_class_recall_held_out": {CLASS_NAMES[i]: float(rec_out[i])
                                      for i in range(len(CLASS_NAMES))},
        "note": "CWRU load conditions differ in shaft speed as well as load, so this is "
                "partly a speed-invariance test. Per-segment z-scoring does not address "
                "frequency shift; order tracking would. A drop here is the expected "
                "result and bounds what in-distribution CWRU accuracy establishes.",
    }


def cross_bearing_experiment(X, y, meta, groups, epochs=30, batch_size=64, skip=False):
    """Test on faulty bearings the network has never met. Added in Revision 4.

    A by-recording split is not enough on CWRU. Each fault type and diameter is one
    physical bearing recorded at four loads, so a held-out recording of the 0.007 inch
    inner-race fault has three siblings from the SAME bearing in training. The network
    can recognise the bearing instead of the fault. Here every recording of one fault
    diameter is held out in turn, so each faulty test bearing is new to the model. There
    is only one healthy bearing, so healthy recall is still measured on a bearing seen
    in training, at a held-out load.
    """
    if skip:
        return {"status": "skipped by --no-cross-load"}
    sizes = sorted({m["bearing"] for m in meta if m["bearing"]})
    loads = sorted({m["load"] for m in meta if m["load"] is not None})
    if len(sizes) < 2 or len(loads) < 2:
        return {"status": "NOT RUN — fault diameter or load is not derivable from the filenames",
                "diameters_found": sizes}
    from tensorflow import keras
    Xn = normalise_per_segment(X)[..., None]
    folds, truth, pred = [], [], []
    for k, size in enumerate(sizes):
        held = [m["group"] for m in meta if m["bearing"] == size
                or (m["bearing"] is None and m["load"] == loads[k % len(loads)])]
        te = np.isin(groups, held)
        idx = np.where(~te)[0]
        perm = np.random.default_rng(RANDOM_SEED).permutation(idx)
        v, t = perm[: len(perm) // 8], perm[len(perm) // 8:]
        cw = compute_class_weight("balanced", classes=np.unique(y[t]), y=y[t])
        model = build_model(window=X.shape[1])
        model.fit(Xn[t], y[t], validation_data=(Xn[v], y[v]), epochs=min(epochs, 40),
                  batch_size=batch_size, verbose=0,
                  class_weight={int(c): float(w) for c, w in zip(np.unique(y[t]), cw)},
                  callbacks=[keras.callbacks.EarlyStopping(
                      monitor="val_accuracy", patience=5, restore_best_weights=True)])
        p = model.predict(Xn[te], verbose=0).argmax(1)
        rec = precision_recall_fscore_support(y[te], p, labels=range(len(CLASS_NAMES)),
                                              zero_division=0)[1]
        folds.append({"held_out_diameter": size, "macro_recall": float(np.mean(rec)),
                      "per_class_recall": {n: float(r) for n, r in zip(CLASS_NAMES, rec)}})
        truth.append(y[te]); pred.append(p)
        keras.backend.clear_session()
    truth, pred = np.concatenate(truth), np.concatenate(pred)
    rows, ok = tier2_assessment(truth, pred)
    return {"status": "RUN", "folds": folds, "per_class_metrics": rows,
            "macro_recall": float(np.mean([r["recall"] for r in rows])),
            "tier2_gate_passed": bool(ok),
            "confusion_matrix": confusion_matrix(
                truth, pred, labels=range(len(CLASS_NAMES))).tolist(),
            "note": "Pooled over the folds. Each faulty test bearing is absent from "
                    "training; the single healthy bearing is not."}


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="PM-GOV ML Demonstration 2 — CNN on CWRU")
    ap.add_argument("--data-dir", default="./data/cwru")
    ap.add_argument("--out-dir", default="./outputs/demo2")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--rpm", type=float, default=1797, help="shaft speed for fault frequencies")
    ap.add_argument("--sample-rate", type=float, default=SAMPLE_RATE,
                    help="sampling rate of the files in --data-dir. The CWRU archive "
                         "holds 12 kHz and 48 kHz drive-end recordings; reading a "
                         "48 kHz file as 12 kHz gets both axes wrong by 4x.")
    ap.add_argument("--no-cross-load", action="store_true",
                    help="skip the cross-condition hold-out even when loads are known")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    np.random.seed(RANDOM_SEED)
    fs = float(args.sample_rate)

    print("[1/7] loading and segmenting")
    X, y, groups, meta = load_dataset(args.data_dir, int(fs))
    balance = dict(zip(CLASS_NAMES, np.bincount(y, minlength=len(CLASS_NAMES)).tolist()))
    print(f"      {len(X):,} segments from {len(meta)} recordings")
    print(f"      class balance: {balance}")

    channels = sorted({m["channel"] for m in meta})
    if len(channels) > 1:
        raise SystemExit(
            f"Mixed accelerometer channels in the data directory: {channels}. A set that "
            "mixes drive-end and fan-end recordings lets the model separate classes on "
            "sensor channel rather than on fault. Use one channel.")
    print(f"      accelerometer channel: {channels[0]}; sampling rate {fs:,.0f} Hz")

    ff = bearing_fault_frequencies(rpm=args.rpm)
    print("      computed fault frequencies (Hz): "
          + ", ".join(f"{k} {v:.1f}" for k, v in ff.items()))

    plot_class_signals(X, y, f"{args.out_dir}/fig_b1_raw_signals.png")
    plot_class_spectra(X, y, f"{args.out_dir}/fig_b2a_raw_spectra.png")
    print("[2/7] squared-envelope spectrum (the correct early-defect tool)")
    env_meta = plot_envelope_spectra(meta, f"{args.out_dir}/fig_b2b_envelope_spectra.png",
                                     ff, fs=fs)

    print("[3/7] splitting by recording (not by segment)")
    m_tr, m_va, m_te, split_mode = split_by_recording(X, y, groups)
    rms_all, kurt_all = severity_side_channel(X)
    Xn = normalise_per_segment(X)[..., None]
    x_tr, y_tr = Xn[m_tr], y[m_tr]
    x_va, y_va = Xn[m_va], y[m_va]
    x_te, y_te = Xn[m_te], y[m_te]
    print(f"      split mode: {split_mode}")
    print(f"      train {x_tr.shape[0]:,} | validation {x_va.shape[0]:,} | test {x_te.shape[0]:,}")

    # CWRU's fault files outnumber the healthy baselines substantially, so `normal` is
    # usually the MINORITY class — and the gate has a healthy-recall floor. Training
    # without rebalancing gates an imbalanced model against that floor. This is class
    # rebalancing by inverse frequency, NOT the cost-sensitive learning of Chapter 7
    # Section 7.4, which requires an explicit approved FN:FP cost ratio.
    present = np.unique(y_tr)
    cw = compute_class_weight("balanced", classes=present, y=y_tr)
    class_weight = {int(k): float(v) for k, v in zip(present, cw)}
    print(f"      class rebalancing weights (inverse frequency): "
          f"{ {CLASS_NAMES[k]: round(v, 3) for k, v in class_weight.items()} }")

    print("[4/7] training")
    from tensorflow import keras
    model = build_model(window=X.shape[1])
    model.summary()
    cb = [keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=10,
                                        restore_best_weights=True),
          keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=.5, patience=5, min_lr=1e-5)]
    hist = model.fit(x_tr, y_tr, validation_data=(x_va, y_va), epochs=args.epochs,
                     batch_size=args.batch_size, callbacks=cb, class_weight=class_weight,
                     verbose=2)

    print("[5/7] evaluating")
    proba = model.predict(x_te, verbose=0)
    y_pred = proba.argmax(axis=1)
    cm = confusion_matrix(y_te, y_pred, labels=range(len(CLASS_NAMES)))
    print(classification_report(y_te, y_pred, labels=range(len(CLASS_NAMES)),
                                target_names=CLASS_NAMES, zero_division=0))
    rows, tier2_raw = tier2_assessment(y_te, y_pred)
    # A gate that can pass on a leaky split is not a gate.
    tier2 = None if split_mode == "by_segment_fallback" else bool(tier2_raw)
    gate_text = ("NOT ASSESSABLE (split degraded to segment level)" if tier2 is None
                 else ("PASS" if tier2 else "FAIL"))
    print(f"      PM-GOV Tier 2 gate: {gate_text} "
          f"(fault classes: recall >= {TIER2_MIN_RECALL:.0%}, precision >= "
          f"{TIER2_MIN_FAULT_PRECISION:.0%};  healthy class: recall >= "
          f"{TIER2_MIN_HEALTHY_RECALL:.0%})")
    for r in rows:
        print(f"        {r['class']:11s} recall {r['recall']:.4f}  precision {r['precision']:.4f}  "
              f"{'pass' if r['tier2_pass'] else 'FAIL'}  {r['assessment']}")

    cross_load = cross_load_experiment(X, y, meta, groups, class_weight,
                                       epochs=args.epochs, batch_size=args.batch_size,
                                       skip=args.no_cross_load)
    print(f"      cross-condition hold-out: {cross_load['status']}")
    if cross_load.get("macro_recall_held_out") is not None:
        print(f"        in-distribution macro recall {cross_load['macro_recall_in_dist']:.4f}"
              f"  ->  held-out load macro recall "
              f"{cross_load['macro_recall_held_out']:.4f}")

    cross_bearing = cross_bearing_experiment(X, y, meta, groups, epochs=args.epochs,
                                             batch_size=args.batch_size,
                                             skip=args.no_cross_load)
    print(f"      unseen-bearing hold-out: {cross_bearing['status']}")
    for r in cross_bearing.get("per_class_metrics", []):
        print(f"        {r['class']:11s} recall {r['recall']:.4f}  precision {r['precision']:.4f}")
    if "tier2_gate_passed" in cross_bearing:
        print("        Tier 2 gate on unseen bearings: "
              f"{'PASS' if cross_bearing['tier2_gate_passed'] else 'FAIL'}")

    print("[6/7] writing figures")
    plot_confusion(cm, f"{args.out_dir}/fig_b3_confusion_matrix.png")
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(hist.history["accuracy"], label="train")
    ax.plot(hist.history["val_accuracy"], label="validation")
    ax.set_xlabel("epoch"); ax.set_ylabel("accuracy")
    ax.set_title("ML Demonstration 2 — training history"); ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(f"{args.out_dir}/fig_b4_training_history.png", dpi=150)
    plt.close(fig)

    print("[7/7] saving model and registry entry")
    model.save(f"{args.out_dir}/pmgov_cwru_cnn.keras")
    np.savez_compressed(f"{args.out_dir}/test_split.npz", x=x_te, y=y_te, proba=proba,
                        rms=rms_all[m_te], kurtosis=kurt_all[m_te],
                        recording=np.array([meta[g]["file"] for g in groups[m_te]]))

    model_card = {
        "model_id": "PMGOV-DEMO2-CNN-CWRU",
        "version": "1.0.0",
        "task": "four-class bearing fault classification",
        "architecture": "Conv1D(64,16,s2)-BN-MP -> Conv1D(128,8)-BN-MP -> Conv1D(256,4)-BN-GAP "
                        "-> Dense(128)-Dropout(0.3) -> Softmax(4)",
        "parameters": int(model.count_params()),
        "training_data": {
            "dataset": f"CWRU Bearing Data Center, {fs:,.0f} Hz, channel {channels[0]}",
            "classes": CLASS_NAMES,
            "class_balance_segments": balance,
            "window_samples": int(X.shape[1]), "stride_samples": STRIDE,
            "sample_rate_hz": fs,
            "recordings": len(meta),
            "recordings_decimated_to_common_rate": [
                {"file": m["file"], "original_rate_hz": m["original_rate_hz"]}
                for m in meta if m["original_rate_hz"] != fs],
            "test_recordings": sorted({meta[g]["file"] for g in groups[m_te]}),
            "segments": {"train": int(m_tr.sum()), "validation": int(m_va.sum()),
                         "test": int(m_te.sum())},
            "split_mode": split_mode,
            "split_strategy": ("by source recording, never by segment"
                               if split_mode == "by_recording" else
                               "DEGRADED: stratified by segment, because there were too "
                               "few recordings to split by recording. Overlapping windows "
                               "appear on both sides of the split and the metrics below "
                               "are optimistic."),
            "class_rebalancing": {
                "method": "inverse-frequency class weights",
                "weights": {CLASS_NAMES[k]: v for k, v in class_weight.items()},
                "note": "Class rebalancing, NOT the cost-sensitive learning of Chapter 7 "
                        "Section 7.4, which requires an explicit approved FN:FP cost ratio.",
            },
            "normalisation": "per-segment z-score (amplitude-invariant; discards "
                             "broadband severity level — see severity_side_channel)",
        },
        "fault_frequencies_hz": {k: float(v) for k, v in ff.items()},
        "fault_frequency_notes": {
            "BSF": "ball spin frequency (rotation of a ball about its own axis)",
            "BDF": "ball defect frequency = 2 x BSF; this is the value CWRU's own "
                   "multiplier table lists (4.7135 x shaft frequency)",
        },
        "envelope_analysis": {
            "method": "band-pass by envelope kurtosis -> Hilbert envelope -> squared "
                      "envelope spectrum",
            "rationale": "Early-stage localised defects modulate a high-frequency "
                         "structural resonance and are invisible as lines in the raw "
                         "acceleration spectrum (Chapter 7, Section 7.3).",
            "per_class": env_meta,
        },
        "severity_channel": {
            "fields": ["rms", "kurtosis"],
            "computed_on": "un-normalised segments",
            "note": "Not model inputs. This is the severity information per-segment "
                    "z-scoring destroys, saved in test_split.npz so the Operational "
                    "Layer can trend it. Severity assessment is out of scope for this "
                    "classifier.",
        },
        "per_class_metrics": rows,
        "confusion_matrix": cm.tolist(),
        "cross_condition_experiment": cross_load,
        "unseen_bearing_experiment": cross_bearing,
        "pmgov": {
            "tier2_gate_passed": tier2,
            "tier2_gate_reason": (None if tier2 is not None else
                                  "split degraded to segment level; gate not assessable"),
            "tier2_criteria": {"min_recall_fault_classes": TIER2_MIN_RECALL,
                               "implied_max_false_negative_rate": 1 - TIER2_MIN_RECALL,
                               "min_precision_fault_classes": TIER2_MIN_FAULT_PRECISION,
                               "min_recall_healthy_class": TIER2_MIN_HEALTHY_RECALL,
                               "note": "Figure 4.2's false positive rate is the false "
                                       "DISCOVERY rate, 1 - precision."},
            "explanation_method": "KernelSHAP in band space and LIME; see Appendix C",
            "known_limitations": [
                "CWRU is a laboratory test rig with seeded faults; field bearings degrade "
                "progressively and the signature differs.",
                "In-distribution accuracy on CWRU is high for almost any architecture; it is "
                "not evidence of field performance.",
                "CWRU drive-end faults are all on one bearing type (SKF 6205-2RS JEM), so "
                "nothing here bears on transfer across bearing geometries.",
                "Cross-load generalisation must be validated separately before Tier 2 "
                "deployment; see cross_condition_experiment for what was and was not run.",
                "Per-segment normalisation discards broadband severity and does not address "
                "the shaft-speed differences between CWRU load conditions.",
                "Ball fault recall is typically the weakest class and is the one to inspect.",
            ],
        },
        "random_seed": RANDOM_SEED,
    }
    with open(f"{args.out_dir}/model_card.json", "w") as fh:
        json.dump(model_card, fh, indent=2)
    print(f"\nDone. Artefacts in {args.out_dir}")


if __name__ == "__main__":
    main()
