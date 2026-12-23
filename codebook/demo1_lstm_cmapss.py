"""
PM-GOV Framework — ML Demonstration 1
Remaining Useful Life prediction with an LSTM on NASA C-MAPSS FD001.

Referenced in Chapter 2; documented in Appendix A.

DATASET
    NASA Turbofan Engine Degradation Simulation Data Set (C-MAPSS).
    https://www.nasa.gov/intelligent-systems-division/  (Prognostics Data Repository)
    Place train_FD001.txt, test_FD001.txt and RUL_FD001.txt in ./data/

    Columns: unit, cycle, op_setting_1..3, sensor_1..21  (26 columns, whitespace separated)

REQUIREMENTS
    python>=3.9  numpy  pandas  scikit-learn  matplotlib  tensorflow>=2.12

RUN
    python demo1_lstm_cmapss.py --data-dir ./data --epochs 60

PM-GOV NOTE
    Every artefact this script writes to ./outputs is a Technical Layer validation
    record: the metrics JSON is the evidence submitted to the Model Review Committee,
    and model_card.json is the model registry entry required before deployment.

CORRECTION NOTICE (Revision 3)
    Four defects were corrected after technical review. See Appendix H.7.

    1. The model card asserted "statistics_stored_with_model": true while the scaler
       was never serialised, so the saved model was unusable on new data and the
       registry entry claimed a control that did not exist — in the very script whose
       comment warns that recomputing normalisation statistics on live data is a
       common and silent source of production degradation. The scaler is now written
       to scaler.json and the flag is set from whether that write succeeded.
    2. metrics.json placed validation and test figures side by side although they
       were computed on different objects: all sliding windows from 20 engines
       against one window per engine for 100 engines. RMSE on the former is
       systematically lower because easy early-life windows dominate it, and
       nasa_score is a SUM, so the two differed by roughly the ratio of sample
       counts. Validation is now reported BOTH ways, the per-unit NASA score is
       reported alongside the sum, and the file states which quantity Appendix A's
       published range is comparable to.
    3. No demonstration produced an uncertainty interval, although the book makes
       uncertainty quantification a Technical Layer requirement in three places. The
       model now emits an 80 per cent prediction interval by Monte Carlo dropout and
       reports interval coverage, so the chain from a distributional output to a
       banded escalation is shown rather than asserted.
    4. Chapter 2 promised a "governance failure scenario" in which the model keeps
       predicting after sensor 9 begins to drift, with the effect quantified. It did
       not exist in this file. It is implemented in `drift_scenario()` and gives
       Chapter 7, Section 7.6 the worked example it lacked.
"""

import argparse
import json
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RANDOM_SEED = 42
SEQUENCE_LENGTH = 30
RUL_CLIP = 125           # standard C-MAPSS practice: degradation is not observable early
VALIDATION_UNITS = 20    # held out by engine unit, never by row

COLUMNS = (["unit", "cycle"]
           + [f"op_setting_{i}" for i in (1, 2, 3)]
           + [f"sensor_{i}" for i in range(1, 22)])

# Sensors 1, 5, 6, 10, 16, 18 and 19 are constant or NEAR-constant in FD001 and carry
# no usable information. Sensor 6 is not strictly constant: it takes a small number of
# discrete values, which is why the wording matters for anyone checking the list.
DROP_SENSORS = [1, 5, 6, 10, 16, 18, 19]
FEATURE_COLUMNS = [f"sensor_{i}" for i in range(1, 22) if i not in DROP_SENSORS]

MC_DROPOUT_PASSES = 50   # forward passes with dropout active, for the prediction interval
INTERVAL = 0.80          # nominal coverage of the reported prediction interval
DRIFT_SENSOR = "sensor_9"
DRIFT_MAX_GAIN = 0.04    # terminal multiplicative drift in the governance-failure arm


# --------------------------------------------------------------------------- data
def load_split(data_dir, name):
    """Read one whitespace-separated C-MAPSS file into a DataFrame."""
    path = os.path.join(data_dir, name)
    df = pd.read_csv(path, sep=r"\s+", header=None, engine="python")
    df = df.dropna(axis=1, how="all")
    df.columns = COLUMNS[:df.shape[1]]
    return df


def add_training_rul(df, clip=RUL_CLIP):
    """RUL for a training unit = last cycle of that unit minus current cycle."""
    last = df.groupby("unit")["cycle"].transform("max")
    df = df.copy()
    df["RUL"] = (last - df["cycle"]).clip(upper=clip)
    return df


def add_test_rul(df, rul_truth, clip=RUL_CLIP):
    """Test units are truncated; true remaining RUL is supplied separately."""
    rul_truth = rul_truth.copy()
    rul_truth.columns = ["RUL_end"]
    rul_truth["unit"] = np.arange(1, len(rul_truth) + 1)
    last = df.groupby("unit")["cycle"].max().rename("last_cycle").reset_index()
    merged = last.merge(rul_truth, on="unit")
    df = df.merge(merged[["unit", "last_cycle", "RUL_end"]], on="unit")
    df["RUL"] = (df["last_cycle"] - df["cycle"] + df["RUL_end"]).clip(upper=clip)
    return df.drop(columns=["last_cycle", "RUL_end"])


def fit_scaler(train_df, columns):
    """Min-max statistics computed on TRAINING DATA ONLY and stored with the model.

    PM-GOV Technical Layer: recomputing normalisation statistics on live data is a
    common and silent source of production degradation (Chapter 7, Section 7.3).
    """
    lo = train_df[columns].min()
    hi = train_df[columns].max()
    span = (hi - lo).replace(0, 1.0)
    return {"min": lo.to_dict(), "max": hi.to_dict(), "span": span.to_dict()}


def apply_scaler(df, scaler, columns):
    out = df.copy()
    for c in columns:
        out[c] = (out[c] - scaler["min"][c]) / scaler["span"][c]
    return out


def make_sequences(df, columns, seq_len=SEQUENCE_LENGTH):
    """Sliding windows within each engine unit. Windows never cross unit boundaries."""
    xs, ys, units = [], [], []
    for unit, g in df.groupby("unit"):
        g = g.sort_values("cycle")
        values = g[columns].to_numpy(dtype="float32")
        targets = g["RUL"].to_numpy(dtype="float32")
        if len(g) < seq_len:
            # Pad short units at the front by repeating the first observation.
            pad = seq_len - len(g)
            values = np.vstack([np.repeat(values[:1], pad, axis=0), values])
            targets = np.concatenate([np.repeat(targets[:1], pad), targets])
        for end in range(seq_len, len(values) + 1):
            xs.append(values[end - seq_len:end])
            ys.append(targets[end - 1])
            units.append(unit)
    return np.asarray(xs, dtype="float32"), np.asarray(ys, dtype="float32"), np.asarray(units)


def last_sequence_per_unit(df, columns, seq_len=SEQUENCE_LENGTH):
    """For test evaluation: one window per unit, ending at its final observed cycle."""
    xs, ys, units = [], [], []
    for unit, g in df.groupby("unit"):
        g = g.sort_values("cycle")
        values = g[columns].to_numpy(dtype="float32")
        if len(values) < seq_len:
            pad = seq_len - len(values)
            values = np.vstack([np.repeat(values[:1], pad, axis=0), values])
        xs.append(values[-seq_len:])
        ys.append(g["RUL"].to_numpy(dtype="float32")[-1])
        units.append(unit)
    return np.asarray(xs, "float32"), np.asarray(ys, "float32"), np.asarray(units)


# --------------------------------------------------------------------------- model
def build_model(seq_len, n_features, seed=RANDOM_SEED):
    from tensorflow import keras
    from tensorflow.keras import layers

    keras.utils.set_random_seed(seed)
    model = keras.Sequential([
        layers.Input(shape=(seq_len, n_features)),
        layers.LSTM(96, return_sequences=True),
        layers.Dropout(0.2),
        layers.LSTM(64, return_sequences=False),
        layers.Dropout(0.2),
        layers.Dense(64, activation="relu"),
        layers.Dense(1, activation="linear"),
    ], name="pmgov_rul_lstm")
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="mse",
                  metrics=[keras.metrics.RootMeanSquaredError(name="rmse"),
                           keras.metrics.MeanAbsoluteError(name="mae")])
    return model


def mc_dropout_predict(model, x, passes=MC_DROPOUT_PASSES, interval=INTERVAL,
                       clip=RUL_CLIP):
    """Prediction interval by Monte Carlo dropout.

    The two Dropout layers are left ACTIVE at inference and the forward pass is
    repeated, which samples an approximate posterior over the network's weights. The
    spread of those samples is an epistemic uncertainty estimate.

    Why this is in the Technical Layer rather than an extra: Chapter 2, Section 2.2
    requires regression outputs to carry "calibration, uncertainty quantification and
    interval specification to be operationally useful"; Section 2.5 expects RUL "as a
    distribution (mean estimate plus or minus uncertainty interval)"; and Table 8.3's
    Model Governance Protocol requires calibration assessment as validation evidence.
    A point RUL cannot drive a probability-banded escalation, because there is no
    probability in it.

    MC dropout is the cheapest credible option, not the best one. It understates
    aleatoric uncertainty and its calibration depends on the dropout rate, so the
    REALISED coverage is reported next to the nominal level: a nominal 80 per cent
    interval that covers 55 per cent of outcomes is evidence against the model's
    uncertainty estimate, and that is the number the Model Review Committee needs.
    """
    lo_q = (1.0 - interval) / 2.0
    hi_q = 1.0 - lo_q
    draws = np.stack([np.clip(model(x, training=True).numpy().ravel(), 0, clip)
                      for _ in range(passes)], axis=0)
    return (draws.mean(axis=0), np.quantile(draws, lo_q, axis=0),
            np.quantile(draws, hi_q, axis=0), draws.std(axis=0))


def interval_metrics(y_true, lo, hi, interval=INTERVAL):
    y_true = np.asarray(y_true, "float64")
    covered = (y_true >= lo) & (y_true <= hi)
    return {
        "nominal_coverage": float(interval),
        "realised_coverage": float(np.mean(covered)),
        "mean_interval_width_cycles": float(np.mean(hi - lo)),
        "median_interval_width_cycles": float(np.median(hi - lo)),
        "method": f"Monte Carlo dropout, {MC_DROPOUT_PASSES} passes",
        "reading": ("Realised coverage well below nominal means the model is "
                    "over-confident and its interval must not be used to set an "
                    "escalation band until it is recalibrated."),
    }


def drift_scenario(model, scaled_test_df, columns, y_true, baseline_pred,
                   sensor=DRIFT_SENSOR, max_gain=DRIFT_MAX_GAIN, clip=RUL_CLIP):
    """The governance-failure scenario: an uncaught sensor calibration drift.

    One sensor develops a slow multiplicative calibration error. Nothing fails, no
    alarm is raised, and the model goes on producing confident RUL estimates from an
    input distribution that has moved underneath it. The drift ramps linearly from
    zero at the first cycle of each engine's record to `max_gain` at its last, applied
    AFTER normalisation so the shift is expressed in the model's own input space.

    The quantity to look at is not RMSE. It is the LATE-PREDICTION RATE: a model that
    systematically over-estimates remaining life produces missed failures, which is
    the governed error direction (Chapter 7, Section 7.4). This is the worked example
    Chapter 7, Section 7.6's input-distribution monitor exists to catch, and the point
    is that the technical system gives no indication at all without one.
    """
    if sensor not in columns:
        return {"status": f"NOT RUN — {sensor} is not in the feature set"}
    df = scaled_test_df.copy()
    pos = df.groupby("unit")["cycle"].transform(lambda c: (c - c.min())
                                                / max(c.max() - c.min(), 1))
    df[sensor] = df[sensor].to_numpy() * (1.0 + max_gain * pos.to_numpy())
    x_d, y_d, units_d = last_sequence_per_unit(df, columns)
    pred_d = np.clip(model.predict(x_d, verbose=0).ravel(), 0, clip)
    base = regression_metrics(y_true, baseline_pred)
    drifted = regression_metrics(y_d, pred_d)
    psi = population_stability_index(
        np.asarray(scaled_test_df[sensor], dtype="float64"),
        np.asarray(df[sensor], dtype="float64"))
    return {
        "status": "RUN",
        "sensor": sensor,
        "terminal_gain": max_gain,
        "input_distribution_psi": psi,
        "psi_trigger_threshold": 0.20,
        "psi_would_have_fired": bool(psi >= 0.20),
        "baseline": {"rmse": base["rmse"], "nasa_score": base["nasa_score"],
                     "late_prediction_rate": base["late_prediction_rate"],
                     "mean_late_error": base["mean_late_error"]},
        "drifted": {"rmse": drifted["rmse"], "nasa_score": drifted["nasa_score"],
                    "late_prediction_rate": drifted["late_prediction_rate"],
                    "mean_late_error": drifted["mean_late_error"]},
        "delta": {"rmse": drifted["rmse"] - base["rmse"],
                  "nasa_score": drifted["nasa_score"] - base["nasa_score"],
                  "late_prediction_rate": (drifted["late_prediction_rate"]
                                           - base["late_prediction_rate"])},
        "governance_reading": (
            "No component failed and no error was raised. The model continued to "
            "produce predictions, and the only indication available at the moment of "
            "decision was the input-distribution monitor. Without the Chapter 7 "
            "Section 7.6 monitor in place, this degradation is invisible until "
            "failures are missed in the field."),
        "units": int(len(units_d)),
    }


def population_stability_index(reference, current, bins=10):
    """PSI between two samples of one feature — the Chapter 7 Section 7.6 monitor.

    Computed on quantile bins of the reference sample, with a small floor so that an
    empty bin does not produce an infinite value.
    """
    ref = np.asarray(reference, dtype="float64")
    cur = np.asarray(current, dtype="float64")
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    r, _ = np.histogram(ref, bins=edges)
    c, _ = np.histogram(cur, bins=edges)
    r = np.maximum(r / max(r.sum(), 1), 1e-6)
    c = np.maximum(c / max(c.sum(), 1), 1e-6)
    return float(np.sum((c - r) * np.log(c / r)))


# --------------------------------------------------------------------------- metrics
def nasa_score(y_true, y_pred):
    """The asymmetric C-MAPSS scoring function.

    Late predictions (the model says more life remains than there is) are penalised
    far more heavily than early ones. This is the same asymmetry PM-GOV encodes as
    the false-negative to false-positive cost ratio (Chapter 7, Section 7.4).
    """
    d = np.asarray(y_pred, dtype="float64") - np.asarray(y_true, dtype="float64")
    return float(np.sum(np.where(d < 0, np.exp(-d / 13.0) - 1.0, np.exp(d / 10.0) - 1.0)))


def regression_metrics(y_true, y_pred):
    y_true = np.asarray(y_true, "float64")
    y_pred = np.asarray(y_pred, "float64").ravel()
    err = y_pred - y_true
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    late = err > 0
    return {
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "mae": float(np.mean(np.abs(err))),
        "r2": float(1 - ss_res / ss_tot) if ss_tot else float("nan"),
        "nasa_score": nasa_score(y_true, y_pred),
        # The NASA score is a SUM over samples, so it is not comparable between two
        # sets of different size. The per-unit mean is reported so it can be.
        "nasa_score_per_sample": nasa_score(y_true, y_pred) / max(len(y_true), 1),
        "n_samples": int(len(y_true)),
        "mean_error": float(np.mean(err)),
        "late_prediction_rate": float(np.mean(late)),
        "mean_late_error": float(np.mean(err[late])) if late.any() else 0.0,
    }


# --------------------------------------------------------------------------- plots
def plot_history(history, path):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(history.history["rmse"], label="train")
    ax.plot(history.history["val_rmse"], label="validation")
    ax.set_xlabel("epoch"); ax.set_ylabel("RMSE (cycles)")
    ax.set_title("ML Demonstration 1 — training history")
    ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_predictions(y_true, y_pred, path):
    order = np.argsort(y_true)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(np.asarray(y_true)[order], label="true RUL", linewidth=2)
    ax.plot(np.asarray(y_pred).ravel()[order], label="predicted RUL", alpha=.75)
    ax.set_xlabel("test engine (sorted by true RUL)"); ax.set_ylabel("RUL (cycles)")
    ax.set_title("ML Demonstration 1 — predicted vs true RUL, FD001 test set")
    ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_error_distribution(y_true, y_pred, path):
    err = np.asarray(y_pred).ravel() - np.asarray(y_true)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(err, bins=30, edgecolor="white")
    ax.axvline(0, color="k", linewidth=1)
    ax.set_xlabel("prediction error (cycles);  positive = late, the costly direction")
    ax.set_ylabel("engines")
    ax.set_title("ML Demonstration 1 — error distribution")
    ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_degradation_trajectory(model, scaled_test_df, unit, path):
    """Rolling RUL prediction for one engine — the Trust Layer view an engineer reads.

    `scaled_test_df` must already have been passed through apply_scaler().
    """
    g = scaled_test_df[scaled_test_df["unit"] == unit].sort_values("cycle")
    values = g[FEATURE_COLUMNS].to_numpy("float32")
    cycles, preds = [], []
    for end in range(SEQUENCE_LENGTH, len(values) + 1):
        window = values[end - SEQUENCE_LENGTH:end][None, ...]
        preds.append(float(model.predict(window, verbose=0)[0, 0]))
        cycles.append(int(g["cycle"].iloc[end - 1]))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(cycles, preds, label="predicted RUL", linewidth=2)
    ax.plot(cycles, g["RUL"].to_numpy()[SEQUENCE_LENGTH - 1:], "--", label="true RUL")
    ax.set_xlabel("operating cycle"); ax.set_ylabel("RUL (cycles)")
    ax.set_title(f"ML Demonstration 1 — degradation trajectory, test engine {unit}")
    ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="PM-GOV ML Demonstration 1 — LSTM RUL on C-MAPSS FD001")
    ap.add_argument("--data-dir", default="./data")
    ap.add_argument("--out-dir", default="./outputs/demo1")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--subset", default="FD001")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    np.random.seed(RANDOM_SEED)

    # ---- Step 1  Load and label -------------------------------------------------
    print("[1/8] loading data")
    train_raw = load_split(args.data_dir, f"train_{args.subset}.txt")
    test_raw = load_split(args.data_dir, f"test_{args.subset}.txt")
    rul_truth = load_split(args.data_dir, f"RUL_{args.subset}.txt").iloc[:, :1]

    train_df = add_training_rul(train_raw)
    test_df = add_test_rul(test_raw, rul_truth)
    print(f"      train: {train_df['unit'].nunique()} engines, {len(train_df):,} cycles")
    print(f"      test : {test_df['unit'].nunique()} engines, {len(test_df):,} cycles")

    # ---- Step 2  Split by UNIT, never by row ------------------------------------
    # Rows from the same engine are serially correlated. Splitting by row leaks
    # near-identical neighbours into validation and inflates measured performance.
    rng = np.random.default_rng(RANDOM_SEED)
    units = np.sort(train_df["unit"].unique())
    val_units = set(rng.choice(units, size=VALIDATION_UNITS, replace=False).tolist())
    tr = train_df[~train_df["unit"].isin(val_units)]
    va = train_df[train_df["unit"].isin(val_units)]
    print(f"[2/8] split by engine: {tr['unit'].nunique()} train / {va['unit'].nunique()} validation")

    # ---- Step 3  Scale on training only -----------------------------------------
    scaler = fit_scaler(tr, FEATURE_COLUMNS)
    tr_s, va_s, te_s = (apply_scaler(d, scaler, FEATURE_COLUMNS) for d in (tr, va, test_df))

    # ---- Step 4  Window --------------------------------------------------------
    print("[3/8] building sequences")
    x_tr, y_tr, _ = make_sequences(tr_s, FEATURE_COLUMNS)
    x_va, y_va, _ = make_sequences(va_s, FEATURE_COLUMNS)
    x_te, y_te, te_units = last_sequence_per_unit(te_s, FEATURE_COLUMNS)
    print(f"      train {x_tr.shape}  validation {x_va.shape}  test {x_te.shape}")

    # ---- Step 5  Train ---------------------------------------------------------
    from tensorflow import keras
    print("[4/8] training")
    model = build_model(SEQUENCE_LENGTH, len(FEATURE_COLUMNS))
    model.summary()
    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_rmse", patience=12, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_rmse", factor=0.5, patience=6, min_lr=1e-5),
    ]
    history = model.fit(x_tr, y_tr, validation_data=(x_va, y_va),
                        epochs=args.epochs, batch_size=args.batch_size,
                        callbacks=callbacks, verbose=2)

    # ---- Step 6  Evaluate ------------------------------------------------------
    print("[5/8] evaluating")
    y_pred = model.predict(x_te, verbose=0).ravel()
    y_pred = np.clip(y_pred, 0, RUL_CLIP)
    metrics = regression_metrics(y_te, y_pred)

    # Validation is reported BOTH ways, and NEITHER is comparable with the test figure.
    # Over all sliding windows it is dominated by easy early-life windows. Over the last
    # window per validation engine the true RUL is always 0, because training engines run
    # to failure, so it measures only the easiest point on the curve. Revision 3 called
    # that second figure comparable; the first run on real data (2.5 cycles against 13.5
    # on test) showed it is not. Appendix A's range is comparable to the test figure only.
    val_all = regression_metrics(
        y_va, np.clip(model.predict(x_va, verbose=0).ravel(), 0, RUL_CLIP))
    x_va_last, y_va_last, _ = last_sequence_per_unit(va_s, FEATURE_COLUMNS)
    val_last = regression_metrics(
        y_va_last, np.clip(model.predict(x_va_last, verbose=0).ravel(), 0, RUL_CLIP))
    for k, v in metrics.items():
        print(f"      test {k:26s} {v:12.4f}")
    print(f"      validation (all windows, n={val_all['n_samples']}) RMSE "
          f"{val_all['rmse']:.2f} — NOT comparable with the test figure")
    print(f"      validation (last window per engine, n={val_last['n_samples']}) RMSE "
          f"{val_last['rmse']:.2f} — true RUL is 0 for all of them; NOT comparable either")

    print("[5b/8] prediction interval by Monte Carlo dropout")
    mc_mean, mc_lo, mc_hi, mc_sd = mc_dropout_predict(model, x_te)
    iv = interval_metrics(y_te, mc_lo, mc_hi)
    print(f"      nominal {iv['nominal_coverage']:.0%} interval covers "
          f"{iv['realised_coverage']:.1%} of outcomes; mean width "
          f"{iv['mean_interval_width_cycles']:.1f} cycles")

    print("[5c/8] governance-failure scenario: uncaught sensor calibration drift")
    drift = drift_scenario(model, te_s, FEATURE_COLUMNS, y_te, y_pred)
    if drift.get("status") == "RUN":
        print(f"      {drift['sensor']} drifts to {drift['terminal_gain']:+.1%} by end of life")
        print(f"      late-prediction rate {drift['baseline']['late_prediction_rate']:.1%}"
              f"  ->  {drift['drifted']['late_prediction_rate']:.1%}"
              f"   (RMSE {drift['baseline']['rmse']:.2f} -> {drift['drifted']['rmse']:.2f})")
        print(f"      input-distribution PSI {drift['input_distribution_psi']:.4f}; "
              f"Section 7.6 trigger at 0.20 "
              f"{'WOULD have fired' if drift['psi_would_have_fired'] else 'would NOT have fired'}")

    # ---- Step 7  Artefacts -----------------------------------------------------
    print("[6/8] writing figures")
    plot_history(history, f"{args.out_dir}/fig_a1_training_history.png")
    plot_predictions(y_te, y_pred, f"{args.out_dir}/fig_a2_predicted_vs_true.png")
    plot_error_distribution(y_te, y_pred, f"{args.out_dir}/fig_a3_error_distribution.png")
    worst = int(te_units[int(np.argmax(np.abs(y_pred - y_te)))])
    plot_degradation_trajectory(model, te_s, worst,
                                f"{args.out_dir}/fig_a4_trajectory_unit_{worst}.png")

    print("[7/8] writing model registry entry")
    model.save(f"{args.out_dir}/pmgov_rul_lstm.keras")
    pd.DataFrame({"unit": te_units, "true_rul": y_te, "predicted_rul": y_pred,
                  "mc_mean_rul": mc_mean, "interval_low": mc_lo, "interval_high": mc_hi,
                  "mc_sd": mc_sd, "error": y_pred - y_te}
                 ).to_csv(f"{args.out_dir}/predictions.csv", index=False)

    # The normalisation statistics ARE part of the model. Without them the saved
    # network cannot be applied to new data, and recomputing them on live data is a
    # common and silent source of production degradation.
    scaler_stored = False
    try:
        with open(f"{args.out_dir}/scaler.json", "w") as fh:
            json.dump({"method": "min-max", "fitted_on": "training split only",
                       "columns": FEATURE_COLUMNS,
                       "min": {k: float(v) for k, v in dict(scaler["min"]).items()},
                       "span": {k: float(v) for k, v in dict(scaler["span"]).items()}},
                      fh, indent=2)
        scaler_stored = True
    except Exception as exc:                          # noqa: BLE001
        print(f"      WARNING: scaler could not be written ({exc}); the model card will "
              f"record that the statistics are NOT stored")

    # The model card IS the PM-GOV model registry entry (Chapter 4, Technical Layer).
    model_card = {
        "model_id": "PMGOV-DEMO1-LSTM-CMAPSS",
        "version": "1.0.0",
        "task": "remaining useful life regression",
        "architecture": "LSTM(96) -> LSTM(64) -> Dense(64) -> Dense(1)",
        "training_data": {
            "dataset": f"NASA C-MAPSS {args.subset}",
            "engines_train": int(tr["unit"].nunique()),
            "engines_validation": int(va["unit"].nunique()),
            "sequence_length": SEQUENCE_LENGTH,
            "rul_clip": RUL_CLIP,
            "features": FEATURE_COLUMNS,
            "dropped_constant_sensors": DROP_SENSORS,
            "split_strategy": "by engine unit, never by row",
        },
        "normalisation": {"method": "min-max", "fitted_on": "training split only",
                          "statistics_stored_with_model": bool(scaler_stored),
                          "statistics_file": "scaler.json" if scaler_stored else None},
        "validation_metrics_all_windows": val_all,
        "validation_metrics_last_window_per_engine": val_last,
        "test_metrics": metrics,
        "metric_comparability_note": (
            "validation_metrics_all_windows is computed over every sliding window from "
            "the validation engines, including the clipped early-life region, and is "
            "systematically better than the test figure for that reason alone. "
            "validation_metrics_last_window_per_engine is not comparable either: training "
            "engines run to failure, so the true RUL is 0 for every one of those windows. "
            "Only test_metrics is comparable with Appendix A's published range on FD001. "
            "nasa_score is a sum; use nasa_score_per_sample to compare sets of "
            "different size."),
        "uncertainty": iv,
        "governance_failure_scenario": drift,
        "pmgov": {
            "data_audit_composite_required": 14,
            "tier_authorised": "Tier 3 as demonstrated; Tier 2 requires target-domain "
                               "validation on the deploying organisation's own assets",
            "explanation_method": "KernelSHAP in band space and LIME; see Appendix C",
            "uncertainty_quantification": (
                "80 per cent prediction interval by Monte Carlo dropout, with realised "
                "coverage reported. A banded escalation may not be driven by this model "
                "until realised coverage is close to nominal."),
            "known_limitations": [
                "Trained on simulated degradation; transfer to field data is not validated.",
                "RUL clipped at 125 cycles, so predictions above that bound are not meaningful.",
                "Single operating condition (FD001); FD002/FD004 multi-condition behaviour differs.",
                "Late-prediction rate must be reported separately: it is the governed error direction.",
                "C-MAPSS trajectories all run to failure, so there is no censoring here. "
                "Censoring is the majority condition in the field (Chapter 7, Section 7.1), "
                "which makes this dataset a poor vehicle for survival methods.",
                "MC dropout understates aleatoric uncertainty; the interval is an "
                "epistemic estimate and its realised coverage is the figure that matters.",
            ],
        },
        "random_seed": RANDOM_SEED,
    }
    with open(f"{args.out_dir}/model_card.json", "w") as fh:
        json.dump(model_card, fh, indent=2)
    with open(f"{args.out_dir}/metrics.json", "w") as fh:
        json.dump({"validation_all_windows": val_all,
                   "validation_last_window_per_engine": val_last,
                   "test": metrics,
                   "uncertainty": iv,
                   "governance_failure_scenario": drift,
                   "comparability": model_card["metric_comparability_note"]}, fh, indent=2)

    print("[8/8] done")
    print(f"\nArtefacts in {args.out_dir}")
    print(f"  test RMSE {metrics['rmse']:.2f} cycles | NASA score {metrics['nasa_score']:.1f} "
          f"({metrics['nasa_score_per_sample']:.3f} per engine) "
          f"| late-prediction rate {metrics['late_prediction_rate']:.1%}")
    print(f"  {iv['nominal_coverage']:.0%} prediction interval realised coverage "
          f"{iv['realised_coverage']:.1%}")


if __name__ == "__main__":
    main()
