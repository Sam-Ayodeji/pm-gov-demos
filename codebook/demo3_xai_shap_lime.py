"""
PM-GOV Framework — ML Demonstration 3
SHAP and LIME explainability applied to the CWRU bearing fault classifier,
with an explanation-concordance quality signal.

Referenced in Chapter 5 (Section 5.6) and developed in Chapter 8 (Section 8.7);
documented in Appendix C.

INPUT
    The trained model and saved test split from ML Demonstration 2:
        ./outputs/demo2/pmgov_cwru_cnn.keras
        ./outputs/demo2/test_split.npz
    Run demo2_cnn_cwru.py first.

REQUIREMENTS
    python>=3.9  numpy  matplotlib  tensorflow>=2.12  shap>=0.44  lime>=0.2
    pip install shap lime

WHAT THIS PRODUCES
    1. SHAP global summary  — which frequency bands the model relies on across a
                              sample of instances. Computed with KernelSHAP IN BAND
                              SPACE and averaged over instances, so the axis really
                              is frequency.
    2. SHAP waterfall       — attribution for one specific prediction. This is the
                              evidential artefact attached to an individual alert.
    3. LIME local           — fast surrogate explanation of the SAME instance. This is
                              what a technician sees at alert time. Its random seed is
                              recorded, because LIME is not deterministic (Chapter 8).
    4. Concordance metric   — rank and sign agreement between the SHAP and LIME
                              attributions, plus a study across many instances testing
                              whether concordance predicts correctness at all.
    5. Counterfactual       — the minimum band-energy change that flips the class,
                              computed and reported in LINEAR energy (per cent and dB).

CORRECTION NOTICE (Revision 3)
    An earlier revision computed the global summary with a GradientExplainer over raw
    time-domain windows and then aggregated the SAMPLE axis using indices built for the
    rFFT bin axis. That aggregation covered only the first 513 of 1,024 samples and
    labelled groups of adjacent time samples as frequency bands. The figure it produced
    could not support the claim made for it. The global summary is now computed in band
    space by the same estimator used for the local explanation. See Appendix H.7.

    Band edges are now geometric (logarithmic in frequency) rather than linear. Under
    the previous linear 32-band split at 187.5 Hz per band, BPFO (107.4 Hz) and BPFI
    (162.2 Hz) for the SKF 6205 fell in the SAME band, so an attribution could not
    discriminate the two faults the classifier separates. They now fall in distinct
    bands.

CORRECTION NOTICE (Revision 4, first run on the real CWRU archive)
    The concordance check compared SHAP contributions with raw LIME slopes. Those are
    different quantities, and their signs disagree for every band that is quieter than
    the background average even when the two methods agree. LIME slopes are now converted
    to contributions (slope x distance from the background mean) before the comparison.
"""

import argparse
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RANDOM_SEED = 42
SAMPLE_RATE = 12_000
CLASS_NAMES = ["normal", "inner_race", "outer_race", "ball"]
N_BANDS = 32                      # frequency bands used as interpretable features
BACKGROUND_SIZE = 100             # SHAP / LIME reference set size
GLOBAL_SAMPLE = 24                # instances averaged for the global summary
GLOBAL_NSAMPLES = 256             # KernelSHAP coalitions per instance, global pass
LOCAL_NSAMPLES = 500              # KernelSHAP coalitions, single-instance pass
STUDY_SAMPLE = 40                 # instances in the concordance-validity study
STUDY_NSAMPLES = 128
CONCORDANCE_THRESHOLD = 0.45      # Spearman rho below this downgrades the alert

EXPERIMENTAL_NOTICE = (
    "EXPERIMENTAL — PROPOSED, NOT VALIDATED. Disagreement between SHAP and LIME is "
    "not a reliable universal indicator of prediction quality. The two methods compute "
    "different quantities, so some divergence is methodological and carries no "
    "information about the prediction at all. Both estimates here explain the SAME "
    "band-space surrogate with different sample budgets, so part of any divergence is "
    "estimator variance rather than a property of the model. The 0.45 rank-correlation "
    "threshold is arbitrary and has no empirical basis. Treat the rule as a hypothesis "
    "to be tested on your own data — the concordance study in step 6 is the test — and "
    "abandon it if concordance does not separate correct from incorrect predictions."
)


# ----------------------------------------------------------- interpretable features
def band_edges(n_bands=N_BANDS, window=1024, fs=SAMPLE_RATE, log_spaced=True):
    """Band edges in rFFT bin index space, with the matching Hz labels.

    Geometric (log-in-frequency) spacing, with every band forced to be at least one
    bin wide. Linear spacing over 0-6 kHz in 32 bands gives 187.5 Hz per band, which
    places BPFO and BPFI for the SKF 6205 drive-end bearing in the same band and makes
    the attribution unable to discriminate the two fault classes. Geometric spacing
    puts the narrow bands where the defect frequencies and their first harmonics are.
    """
    freqs = np.fft.rfftfreq(window, d=1 / fs)
    n = len(freqs)
    if log_spaced and n > n_bands + 1:
        raw = np.geomspace(1.0, n - 1, n_bands)
        edges = [0]
        for v in raw:
            edges.append(min(max(int(round(v)), edges[-1] + 1), n - 1))
        # Forcing a one-bin minimum can saturate at the Nyquist bin; if it does, the
        # spacing is not representable at this window length and linear is used.
        if len(set(edges)) != n_bands + 1:
            edges = np.linspace(0, n - 1, n_bands + 1).astype(int).tolist()
        edges = np.asarray(edges)
    else:
        edges = np.linspace(0, n - 1, n_bands + 1).astype(int)
    labels = [f"{freqs[edges[i]]:.0f}-{freqs[edges[i + 1]]:.0f}Hz" for i in range(n_bands)]
    return edges, labels, freqs


def to_band_energy(X, n_bands=N_BANDS):
    """Project raw windows onto log band energies.

    A SHAP attribution to 'sample 8,412' is useless to a maintenance engineer. An
    attribution to '105-117 Hz' can be checked against the computed bearing fault
    frequencies of Appendix B. Interpretable features are a Trust Layer requirement,
    not a convenience (Chapter 7, Section 7.3).
    """
    X = np.squeeze(np.asarray(X), axis=-1) if np.asarray(X).ndim == 3 else np.asarray(X)
    spec = np.abs(np.fft.rfft(X, axis=1)) ** 2
    edges, _, _ = band_edges(n_bands, window=X.shape[1])
    bands = np.stack([spec[:, edges[i]:edges[i + 1]].mean(axis=1) for i in range(n_bands)],
                     axis=1)
    return np.log1p(bands).astype("float32")


def band_to_signal_model(model, reference_mag, reference_phase, n_bands=N_BANDS,
                         window=1024):
    """Wrap the CNN so it can be explained in band space: f(band_vector) -> p(class).

    A perturbed band vector is realised by rescaling a REFERENCE magnitude spectrum
    band-wise and inverting the FFT with a reference phase. The reference magnitude is
    the mean over the background set, not the instance being explained, so that the
    background band vectors passed to KernelSHAP are realised against a neutral
    reference and the expected value is an expectation over the background rather than
    over synthetic variants of one instance.

    KNOWN INVARIANCE, stated because it bounds what the attribution can mean. The CNN
    is trained on per-segment z-scored windows (Demonstration 2), so the surrogate must
    z-score its output too. Scaling every band by one common factor therefore produces
    a bit-identical input: the map has an exact one-dimensional invariance, and the
    32-band attribution is identifiable only up to that direction. Attributions are
    about the SHAPE of the spectrum, never its overall level. Severity assessment must
    come from a separately trended broadband level (Chapter 7, Section 7.3), not from
    this model or this explanation.
    """
    edges, _, _ = band_edges(n_bands, window=window)
    ref_mag = np.asarray(reference_mag, dtype="float64")
    ref_phase = np.asarray(reference_phase, dtype="float64")
    ref_band = np.log1p(np.array([(ref_mag[edges[i]:edges[i + 1]] ** 2).mean()
                                  for i in range(n_bands)]))

    width = np.diff(edges)
    denom = np.maximum(np.expm1(ref_band), 1e-12)
    ref_spec = ref_mag * np.exp(1j * ref_phase)

    def predict(band_matrix):
        band_matrix = np.atleast_2d(np.asarray(band_matrix, dtype="float64"))
        # LIME perturbs freely and can propose negative log-energies, which correspond to
        # no physical signal. Clamp at zero rather than letting a NaN propagate silently
        # into the explanation.
        scale = np.clip(np.sqrt(np.expm1(np.maximum(band_matrix, 0.0)) / denom), 0.0, 50.0)
        gain = np.ones((len(band_matrix), len(ref_mag)))
        gain[:, edges[0]:edges[-1]] = np.repeat(scale, width, axis=1)
        sig = np.fft.irfft(gain * ref_spec, n=window, axis=1)
        sd = sig.std(axis=1, keepdims=True)
        sd[sd == 0] = 1.0
        out = ((sig - sig.mean(axis=1, keepdims=True)) / sd).astype("float32")
        return model.predict(out[..., None], verbose=0, batch_size=1024)

    predict.band_reference = ref_band
    return predict


def make_reference(x_background):
    """Mean background magnitude spectrum, with the phase of the most typical instance.

    Phase cannot be averaged — averaging phase destroys the waveform — so the phase of
    the background instance whose magnitude spectrum is closest to the background mean
    is used, and the choice is recorded in the decision record.
    """
    X = np.squeeze(np.asarray(x_background), axis=-1) \
        if np.asarray(x_background).ndim == 3 else np.asarray(x_background)
    fft = np.fft.rfft(X, axis=1)
    mag = np.abs(fft)
    mean_mag = mag.mean(axis=0)
    pick = int(np.argmin(np.linalg.norm(mag - mean_mag, axis=1)))
    return mean_mag, np.angle(fft[pick]), pick


# ----------------------------------------------------------------------- explainers
def _kernel_shap(predict_fn, background_bands, instances, nsamples, seed):
    """KernelSHAP in band space. Returns (n_instances, n_bands, n_classes)."""
    import shap
    np.random.seed(seed)                      # KernelSHAP sampling is stochastic
    explainer = shap.KernelExplainer(predict_fn, background_bands)
    vals = explainer.shap_values(np.atleast_2d(instances), nsamples=nsamples, silent=True)
    if isinstance(vals, list):
        vals = np.stack(vals, axis=-1)
    vals = np.asarray(vals)
    if vals.ndim == 2:                        # single instance collapsed
        vals = vals[None, ...]
    return vals, np.asarray(explainer.expected_value, dtype="float64")


def shap_global(predict_fn, background_bands, explain_bands, nsamples=GLOBAL_NSAMPLES,
                seed=RANDOM_SEED):
    """Mean |SHAP| per band over a sample of instances — the Model Review Committee view.

    Computed with the same band-space estimator as the local explanation, so the axis
    is frequency by construction. There is no aggregation step to get wrong.
    """
    vals, _ = _kernel_shap(predict_fn, background_bands, explain_bands, nsamples, seed)
    return np.abs(vals)


def shap_local_kernel(predict_fn, background_bands, instance_bands,
                      nsamples=LOCAL_NSAMPLES, seed=RANDOM_SEED):
    """KernelSHAP for a single instance — the auditor-facing artefact."""
    vals, expected = _kernel_shap(predict_fn, background_bands, instance_bands,
                                  nsamples, seed)
    return vals[0], expected


def additivity_residual(vals, expected, predict_fn, instance_bands, class_idx):
    """|phi_0 + sum(phi) - f(x)| for the explained class.

    KernelSHAP's additivity identity is the only internal check available on a
    sampled attribution. A large residual means the sample budget was too small and
    the attribution should not be placed in an audit trail. PM-GOV records it.
    """
    fx = float(predict_fn(np.atleast_2d(instance_bands))[0, class_idx])
    phi0 = float(np.atleast_1d(expected).ravel()[class_idx]) if np.size(expected) > 1 \
        else float(np.ravel(expected)[0])
    return abs(phi0 + float(vals[:, class_idx].sum()) - fx), phi0, fx


def lime_local(predict_fn, background_bands, instance_bands, labels, seed=RANDOM_SEED,
               num_samples=1000):
    """LIME in band space — the technician-facing artefact.

    LIME is NOT deterministic. Its uniform random sampling means two runs on the same
    input give different explanations; a comparative XAI study scored LIME 0% on the
    identity axiom against SHAP's 100%. That same study reverses the ordering on
    stability (LIME 95.5%, SHAP 85.5%), which is why neither method is treated here as
    the reference for the other. Returns contributions, not raw slopes; see below. PM-GOV requires the random seed to be fixed and
    RECORDED with the explanation in the audit trail (Chapter 8, Section 8.2).
    """
    from lime.lime_tabular import LimeTabularExplainer
    explainer = LimeTabularExplainer(
        training_data=background_bands, feature_names=labels,
        class_names=CLASS_NAMES, mode="classification",
        discretize_continuous=False, random_state=seed)
    exp = explainer.explain_instance(
        instance_bands.ravel(), predict_fn,
        num_features=len(labels), top_labels=len(CLASS_NAMES), num_samples=num_samples)
    predicted = int(np.argmax(predict_fn(instance_bands.reshape(1, -1))[0]))
    weights = dict(exp.as_map()[predicted])
    # LIME returns SLOPES: the change in the class score per standard deviation of a band.
    # SHAP returns CONTRIBUTIONS: how much this instance's value of the band moved the
    # score from the average. The two are comparable only after multiplying each slope by
    # how far this instance sits from the background mean. Without that step a band that
    # is quieter than average has opposite signs under the two methods even when they
    # agree perfectly, and the sign check of concordance() measures nothing.
    z = (instance_bands.ravel() - explainer.scaler.mean_) / explainer.scaler.scale_
    vector = np.zeros(len(labels))
    for idx, w in weights.items():
        vector[idx] = w * z[idx]
    return vector, predicted, exp


# ---------------------------------------------------------------------- concordance
def spearman(a, b):
    """Rank correlation with AVERAGE ranks for ties, without a scipy dependency.

    Ties matter here: LIME frequently returns zero weight for bands outside its
    requested feature count, and argsort(argsort(x)) assigns those arbitrary distinct
    ranks, which biases rho. Average ranks remove that bias.
    """
    def rank(x):
        x = np.asarray(x, dtype="float64")
        order = np.argsort(x, kind="mergesort")
        r = np.empty(len(x), dtype="float64")
        i = 0
        while i < len(x):
            j = i
            while j + 1 < len(x) and x[order[j + 1]] == x[order[i]]:
                j += 1
            r[order[i:j + 1]] = 0.5 * (i + j) + 1.0
            i = j + 1
        return r
    ra, rb = rank(a), rank(b)
    ra -= ra.mean(); rb -= rb.mean()
    denom = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float((ra * rb).sum() / denom) if denom else 0.0


def concordance(shap_vec, lime_vec, threshold=CONCORDANCE_THRESHOLD, top_k=5):
    """PM-GOV explanation concordance check (Chapter 8, Section 8.7).

    STATUS: EXPERIMENTAL — PROPOSED, NOT VALIDATED. See EXPERIMENTAL_NOTICE in this
    module, which is reproduced verbatim from Chapter 8, Section 8.6 and from the head
    of Appendix C. Do not copy this function into a production pipeline as a gate
    without first running the concordance study in step 6 on your own data.

    TIMING. Both attributions are needed to downgrade an alert, and KernelSHAP on this
    surrogate takes minutes (Chapter 8, Table 8.1 classifies SHAP latency as "minutes
    to hours; not suitable for real-time alert display"). The rule is therefore a
    POST-HOC REVIEW CONTROL applied on a sampled or batched basis, not an alert-time
    gate. What is available at the moment of decision determines governance capability
    (Chapter 12, Section 12.2); what is available here is LIME.

    Three quantities are reported. Rank agreement on magnitudes answers "do the two
    methods order the bands the same way". Top-k overlap answers "do they implicate
    the same bands at all". Sign agreement answers "do they agree on the DIRECTION of
    each band's influence" — magnitude-only agreement would score two explanations as
    concordant when one says a band pushes toward the fault and the other says away.
    """
    shap_vec = np.asarray(shap_vec, dtype="float64")
    lime_vec = np.asarray(lime_vec, dtype="float64")
    rho = spearman(np.abs(shap_vec), np.abs(lime_vec))
    top_s = set(np.argsort(np.abs(shap_vec))[-top_k:].tolist())
    top_l = set(np.argsort(np.abs(lime_vec))[-top_k:].tolist())
    overlap = len(top_s & top_l) / top_k
    # Sign agreement over the bands either method considers material.
    material = sorted(top_s | top_l)
    agree = [np.sign(shap_vec[i]) == np.sign(lime_vec[i]) for i in material
             if shap_vec[i] != 0 and lime_vec[i] != 0]
    sign_agreement = float(np.mean(agree)) if agree else 0.0
    passed = bool(rho >= threshold and sign_agreement >= 0.6)
    return {
        "spearman_rho": rho,
        "top_k_overlap": overlap,
        "sign_agreement": sign_agreement,
        "threshold_rho": threshold,
        "threshold_sign_agreement": 0.6,
        "concordant": passed,
        "status": "EXPERIMENTAL — PROPOSED, NOT VALIDATED",
        "control_type": "post-hoc review control, sampled or batched; NOT an alert-time gate",
        "action": "proceed to post-hoc review per escalation matrix" if passed
                  else "FLAG for reliability-engineer review at next batch; "
                       "record divergence against the alert",
    }


def concordance_study(predict_fn, background_bands, x_te, y_te, proba, labels,
                      n=STUDY_SAMPLE, nsamples=STUDY_NSAMPLES, seed=RANDOM_SEED):
    """Does concordance predict correctness? The test Chapter 8 says to run.

    Computes rho for n test instances, stratifies by whether the prediction was right,
    and reports the AUC of rho as a classifier of correctness. AUC at or near 0.5 means
    the rule carries no information on this data and, by Chapter 8's own six-month
    review instruction, should be abandoned rather than shipped.
    """
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(x_te), size=min(n, len(x_te)), replace=False)
    bands = to_band_energy(x_te[idx])
    vals, _ = _kernel_shap(predict_fn, background_bands, bands, nsamples, seed)
    rows = []
    for k, i in enumerate(idx):
        cls = int(proba[i].argmax())
        s = vals[k][:, cls]
        lime_vec, lime_cls, _ = lime_local(predict_fn, background_bands,
                                           bands[k:k + 1], labels, seed=seed,
                                           num_samples=400)
        if lime_cls != cls:
            # Attributions for different classes are not comparable; excluded.
            rows.append({"index": int(i), "excluded": "lime_class != model_class"})
            continue
        rows.append({"index": int(i),
                     "rho": spearman(np.abs(s), np.abs(lime_vec)),
                     "correct": bool(cls == int(y_te[i]))})
    usable = [r for r in rows if "rho" in r]
    pos = [r["rho"] for r in usable if r["correct"]]
    neg = [r["rho"] for r in usable if not r["correct"]]
    if pos and neg:
        wins = sum((a > b) + 0.5 * (a == b) for a in pos for b in neg)
        auc = float(wins / (len(pos) * len(neg)))
    else:
        auc = None
    return {
        "n_requested": int(min(n, len(x_te))),
        "n_usable": len(usable),
        "n_correct": len(pos), "n_incorrect": len(neg),
        "mean_rho_correct": float(np.mean(pos)) if pos else None,
        "mean_rho_incorrect": float(np.mean(neg)) if neg else None,
        "auc_rho_predicts_correct": auc,
        "interpretation": (
            "AUC near 0.50 means explanation concordance carries no information about "
            "correctness on this data and the rule should be abandoned, per Chapter 8's "
            "six-month review instruction. AUC cannot be computed where the sample "
            "contains no incorrect prediction — which is the usual case on CWRU and is "
            "itself a reason this rule is not yet validated."),
        "shap_nsamples": nsamples, "lime_num_samples": 400, "random_seed": seed,
    }


# -------------------------------------------------------------------- counterfactual
def counterfactual(predict_fn, instance_bands, target_class, labels, shap_vec=None,
                   n_bands_search=12, n_steps=16, max_factor=3.0):
    """Smallest single-band ENERGY change that flips the prediction away from target_class.

    The output is an inspection instruction: 'this alert would not have been raised had
    energy in the 105-117 Hz band been 23% lower (-2.3 dB)'. That is something a
    technician can measure (Chapter 8, Section 8.2).

    The perturbation is applied in LINEAR energy and reported in linear energy. The
    feature vector holds log1p(energy); multiplying a log by 1.5 is not a 50% increase
    in energy, it is approximately E' = E**1.5, so an earlier revision reported
    percentages that could be out by an order of magnitude. The change is now applied
    as log1p(expm1(E) * factor) and reported both as a percentage and in dB, because a
    vibration analyst works in dB.

    Bands are searched in order of |SHAP attribution| when an attribution is supplied,
    so the counterfactual interrogates the bands the explanation implicates rather than
    whichever band happens to sit furthest from the mean log-energy.

    The counterfactual is defined on the AMPLITUDE-NORMALISED signal the model consumes
    (see band_to_signal_model). It is a statement about spectral shape, not level.
    """
    base = instance_bands.ravel().astype("float64").copy()
    if shap_vec is not None and len(np.ravel(shap_vec)) == len(base):
        order = np.argsort(-np.abs(np.ravel(shap_vec)))[:n_bands_search]
    else:
        order = np.argsort(-np.abs(base - base.mean()))[:n_bands_search]
    best = None
    for band in order:
        lin0 = float(np.expm1(base[band]))
        if lin0 <= 0:
            continue
        for direction in (-1.0, +1.0):
            for s in range(1, n_steps + 1):
                factor = (1.0 + (max_factor - 1.0) * s / n_steps) if direction > 0 \
                    else (1.0 - 0.98 * s / n_steps)
                vec = base.copy()
                vec[band] = np.log1p(lin0 * factor)
                p = predict_fn(vec.reshape(1, -1))[0]
                if int(np.argmax(p)) != target_class:
                    change = factor - 1.0
                    if best is None or abs(change) < abs(best["relative_energy_change"]):
                        best = {
                            "band_index": int(band), "band": labels[int(band)],
                            "relative_energy_change": float(change),
                            "change_db": float(10.0 * np.log10(max(factor, 1e-12))),
                            "direction": "lower" if change < 0 else "higher",
                            "original_band_energy": lin0,
                            "threshold_band_energy": float(lin0 * factor),
                            "new_class": CLASS_NAMES[int(np.argmax(p))],
                            "defined_on": "amplitude-normalised signal; spectral shape, "
                                          "not overall level",
                        }
                    break
    if best is None:
        return {"band": None,
                "statement": "No single-band change within the search range flips this "
                             "prediction; the evidence is distributed across bands. Present "
                             "the attribution plot instead of a counterfactual threshold."}
    best["statement"] = (f"The alert would not have been raised had energy in the "
                         f"{best['band']} band been {abs(best['relative_energy_change']):.0%} "
                         f"{best['direction']} ({best['change_db']:+.1f} dB; predicted class "
                         f"would become '{best['new_class']}').")
    return best


# --------------------------------------------------------------------------- plots
def plot_shap_summary(agg, labels, class_idx, path, n_instances):
    mean_abs = agg[:, :, class_idx].mean(axis=0)
    order = np.argsort(mean_abs)[-20:]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(range(len(order)), mean_abs[order], color="#2E75B6")
    ax.set_yticks(range(len(order)), [labels[i] for i in order], fontsize=8)
    ax.set_xlabel("mean |SHAP value| in band space")
    ax.set_title(f"ML Demonstration 3, Step 2 — SHAP global summary, class "
                 f"'{CLASS_NAMES[class_idx]}'\nKernelSHAP in band space, mean over "
                 f"{n_instances} instances", fontsize=10)
    ax.grid(axis="x", alpha=.3)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_waterfall(vals, labels, class_idx, base_value, path, top_k=12):
    v = vals[:, class_idx] if vals.ndim == 2 else vals
    order = np.argsort(np.abs(v))[-top_k:]
    contrib = v[order]
    names = [labels[i] for i in order]
    fig, ax = plt.subplots(figsize=(8, 5.5))
    colors = ["#C45911" if c > 0 else "#2E75B6" for c in contrib]
    ax.barh(range(len(contrib)), contrib, color=colors)
    ax.set_yticks(range(len(contrib)), names, fontsize=8)
    ax.axvline(0, color="k", linewidth=.8)
    ax.set_xlabel(f"SHAP contribution toward '{CLASS_NAMES[class_idx]}'  "
                  f"(base value {base_value:.3f})")
    ax.set_title("ML Demonstration 3, Step 3 — SHAP waterfall, single prediction")
    ax.grid(axis="x", alpha=.3)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_shap_vs_lime(shap_vec, lime_vec, labels, conc, path, top_k=15,
                      not_assessable=None):
    order = np.argsort(np.abs(shap_vec))[-top_k:]
    y = np.arange(len(order))
    s = shap_vec[order] / (np.abs(shap_vec[order]).max() or 1)
    l = lime_vec[order] / (np.abs(lime_vec[order]).max() or 1)
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(y - .2, s, height=.4, label="SHAP (normalised)", color="#2E75B6")
    ax.barh(y + .2, l, height=.4, label="LIME (normalised)", color="#E6A817")
    ax.set_yticks(y, [labels[i] for i in order], fontsize=8)
    ax.axvline(0, color="k", linewidth=.8)
    if not_assessable:
        ax.set_title("ML Demonstration 3, Step 5 — explanation concordance "
                     "(EXPERIMENTAL)\nNOT ASSESSABLE: " + not_assessable, fontsize=9)
    else:
        verdict = "CONCORDANT" if conc["concordant"] else "DIVERGENT — flagged for review"
        ax.set_title(f"ML Demonstration 3, Step 5 — explanation concordance "
                     f"(EXPERIMENTAL)\nrho = {conc['spearman_rho']:.3f}, top-5 overlap = "
                     f"{conc['top_k_overlap']:.0%}, sign agreement = "
                     f"{conc['sign_agreement']:.0%}  →  {verdict}", fontsize=10)
    ax.legend(); ax.grid(axis="x", alpha=.3)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="PM-GOV ML Demonstration 3 — SHAP and LIME")
    ap.add_argument("--demo2-dir", default="./outputs/demo2")
    ap.add_argument("--out-dir", default="./outputs/demo3")
    ap.add_argument("--instance", type=int, default=-1,
                    help="test index to explain; -1 selects the highest-confidence fault")
    ap.add_argument("--global-sample", type=int, default=GLOBAL_SAMPLE,
                    help="instances averaged for the global band summary")
    ap.add_argument("--study-sample", type=int, default=STUDY_SAMPLE,
                    help="instances in the concordance-validity study; 0 skips it")
    ap.add_argument("--seed", type=int, default=RANDOM_SEED)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    np.random.seed(args.seed)

    from tensorflow import keras
    print("[1/6] loading model and test split from ML Demonstration 2")
    model = keras.models.load_model(f"{args.demo2_dir}/pmgov_cwru_cnn.keras")
    data = np.load(f"{args.demo2_dir}/test_split.npz")
    x_te, y_te, proba = data["x"], data["y"], data["proba"]
    window = x_te.shape[1]
    _, labels, _ = band_edges(window=window)

    # Pick the instance to explain: the most confident fault prediction by default.
    if args.instance >= 0:
        idx = args.instance
    else:
        fault_conf = np.where(proba.argmax(1) != 0, proba.max(1), -1)
        idx = int(np.argmax(fault_conf))
    pred_class = int(proba[idx].argmax())
    print(f"      explaining test instance {idx}: predicted '{CLASS_NAMES[pred_class]}' "
          f"at {proba[idx, pred_class]:.4f}, actual '{CLASS_NAMES[int(y_te[idx])]}'")

    rng = np.random.default_rng(args.seed)
    bg_idx = rng.choice(len(x_te), size=min(BACKGROUND_SIZE, len(x_te)), replace=False)
    gl_idx = rng.choice(len(x_te), size=min(args.global_sample, len(x_te)), replace=False)

    print("[2/6] building band-space surrogate against the background-mean reference")
    ref_mag, ref_phase, ref_pick = make_reference(x_te[bg_idx])
    predict_fn = band_to_signal_model(model, ref_mag, ref_phase, window=window)
    background_bands = to_band_energy(x_te[bg_idx])
    instance_bands = to_band_energy(x_te[idx:idx + 1])

    print(f"[3/6] SHAP global summary — KernelSHAP in band space over "
          f"{len(gl_idx)} instances")
    agg = shap_global(predict_fn, background_bands, to_band_energy(x_te[gl_idx]),
                      seed=args.seed)
    np.savez_compressed(f"{args.out_dir}/shap_global.npz", mean_abs=agg.mean(axis=0),
                        labels=np.array(labels), n_instances=len(gl_idx))
    plot_shap_summary(agg, labels, pred_class,
                      f"{args.out_dir}/fig_c1_shap_global_summary.png", len(gl_idx))

    print("[4/6] KernelSHAP local attribution (auditor-facing artefact)")
    shap_local, expected = shap_local_kernel(predict_fn, background_bands, instance_bands,
                                             seed=args.seed)
    residual, base_value, fx = additivity_residual(shap_local, expected, predict_fn,
                                                   instance_bands, pred_class)
    print(f"      additivity residual |phi0 + sum(phi) - f(x)| = {residual:.4f}")
    plot_waterfall(shap_local, labels, pred_class, base_value,
                   f"{args.out_dir}/fig_c2_shap_waterfall.png")

    print(f"[5/6] LIME local explanation (technician-facing artefact, seed={args.seed})")
    lime_vec, lime_class, _ = lime_local(predict_fn, background_bands, instance_bands,
                                         labels, seed=args.seed)
    shap_vec = shap_local[:, pred_class] if shap_local.ndim == 2 else shap_local

    if lime_class != pred_class:
        # Comparing attributions computed for two different classes is meaningless.
        # Fail loudly rather than writing a concordance number that means nothing.
        conc = {
            "concordant": None,
            "status": "NOT ASSESSABLE",
            "reason": (f"the surrogate's LIME class ('{CLASS_NAMES[lime_class]}') differs "
                       f"from the model's class on the real signal "
                       f"('{CLASS_NAMES[pred_class]}'); attributions for different "
                       f"classes are not comparable"),
            "action": "no concordance verdict; investigate the surrogate before relying "
                      "on either explanation",
        }
        print(f"      NOT ASSESSABLE: {conc['reason']}")
        plot_shap_vs_lime(shap_vec, lime_vec, labels,
                          {"concordant": False, "spearman_rho": float("nan"),
                           "top_k_overlap": float("nan"),
                           "sign_agreement": float("nan")},
                          f"{args.out_dir}/fig_c3_shap_vs_lime_concordance.png",
                          not_assessable=conc["reason"])
    else:
        conc = concordance(shap_vec, lime_vec)
        print(f"      concordance: rho={conc['spearman_rho']:.3f} "
              f"top-5 overlap={conc['top_k_overlap']:.0%} "
              f"sign agreement={conc['sign_agreement']:.0%} -> {conc['action']}")
        plot_shap_vs_lime(shap_vec, lime_vec, labels, conc,
                          f"{args.out_dir}/fig_c3_shap_vs_lime_concordance.png")

    print("[6/6] counterfactual boundary search, then concordance-validity study")
    cf = counterfactual(predict_fn, instance_bands, pred_class, labels, shap_vec=shap_vec)
    print(f"      {cf['statement']}")

    study = None
    if args.study_sample > 0:
        study = concordance_study(predict_fn, background_bands, x_te, y_te, proba, labels,
                                  n=args.study_sample, seed=args.seed)
        print(f"      concordance study: n={study['n_usable']} usable, "
              f"AUC={study['auc_rho_predicts_correct']}")
        with open(f"{args.out_dir}/concordance_study.json", "w") as fh:
            json.dump(study, fh, indent=2)

    # ---- The decision record (Chapter 8, Table 8.2: one record, five views) --------
    top3 = np.argsort(np.abs(shap_vec))[-3:][::-1]
    record = {
        "record_id": f"PMGOV-DEMO3-{idx:06d}",
        "model": {"model_id": "PMGOV-DEMO2-CNN-CWRU", "version": "1.0.0"},
        "prediction": {
            "class": CLASS_NAMES[pred_class],
            "confidence": float(proba[idx, pred_class]),
            "class_probabilities": {CLASS_NAMES[i]: float(proba[idx, i])
                                    for i in range(len(CLASS_NAMES))},
            # No ground truth field. There is no ground truth at alert time, and a
            # template that carries one teaches implementers to build a field that
            # cannot be populated in deployment. The realised outcome belongs in the
            # separate outcome record below, written when the asset is opened up —
            # which is also what the realised-performance monitor of Chapter 7,
            # Section 7.6 consumes.
        },
        "technician_view": {
            "statement": f"{CLASS_NAMES[pred_class].replace('_', ' ')} fault indicated at "
                         f"{proba[idx, pred_class]:.0%} confidence.",
            "top_contributing_bands": [labels[int(i)] for i in top3],
            "counterfactual": cf["statement"],
            "explanation_method": "LIME",
            "random_seed": args.seed,
            "lime_num_samples": 1000,
        },
        "engineer_view": {
            "shap_attribution_top10": {labels[int(i)]: float(shap_vec[int(i)])
                                       for i in np.argsort(np.abs(shap_vec))[-10:][::-1]},
            "global_summary_figure": "fig_c1_shap_global_summary.png",
            "global_summary_method": "KernelSHAP in band space, mean |phi| over "
                                     f"{len(gl_idx)} instances",
        },
        "auditor_view": {
            "shap_waterfall_figure": "fig_c2_shap_waterfall.png",
            "base_value": base_value,
            "model_output_explained": fx,
            "additivity_residual": residual,
            "explanation_methods": ["SHAP KernelExplainer", "LIME"],
            "shap_random_seed": args.seed,
            "shap_nsamples": LOCAL_NSAMPLES,
            "lime_random_seed": args.seed,
            "lime_num_samples": 1000,
            "band_spacing": "geometric (logarithmic in frequency), 32 bands",
            "surrogate_reference": {
                "magnitude": "mean over background set",
                "phase": f"background instance {ref_pick} (closest to mean magnitude)",
                "known_invariance": "common scaling of all bands yields an identical "
                                    "model input; attribution is identifiable only up to "
                                    "that direction and describes spectral shape, not level",
            },
        },
        "quality_control": conc,
        "concordance_validity_study": study,
        "experimental_status": EXPERIMENTAL_NOTICE,
        "escalation": ("proceed per escalation matrix" if conc.get("concordant")
                       else "flagged at post-hoc review: explanation methods diverge "
                            "or verdict not assessable"),
    }
    outcome_template = {
        "record_id": f"PMGOV-DEMO3-{idx:06d}",
        "outcome_record": {
            "populated_when": "the asset is inspected or opened up, never at alert time",
            "observed_condition": None,
            "observed_fault_mode": None,
            "inspection_date": None,
            "alert_outcome": None,
            "note": "This is a separate record from the decision record. Chapter 7, "
                    "Section 7.6's realised-performance monitor joins the two on "
                    "record_id.",
        },
    }
    with open(f"{args.out_dir}/decision_record.json", "w") as fh:
        json.dump(record, fh, indent=2)
    with open(f"{args.out_dir}/outcome_record_template.json", "w") as fh:
        json.dump(outcome_template, fh, indent=2)
    with open(f"{args.out_dir}/concordance.json", "w") as fh:
        json.dump(conc, fh, indent=2)

    print(f"\nDone. Artefacts in {args.out_dir}")
    print("  decision_record.json is the single immutable record from which all five")
    print("  PM-GOV role views are rendered (Chapter 8, Table 8.2). The realised")
    print("  outcome is written to a separate record, not back into this one.")


if __name__ == "__main__":
    main()
