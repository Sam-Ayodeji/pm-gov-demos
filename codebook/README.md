# PM-GOV Framework — ML Demonstration Codebook

Companion code for *From Failure Prediction to Maintenance Governance: A Practical AI
Framework for Automotive and Heavy Machinery Reliability*.

Each script is self-contained, runs from the command line, and writes its artefacts —
figures, metrics, and a model card — to an output directory. The model card is the
PM-GOV **model registry entry** described in Chapter 4: it is the deliverable, not a
by-product.

---

## Contents

The five demonstrations are numbered 1 to 5 throughout the book, the appendices and
these files. There is no "Demonstration Note" and no separate lettered scheme.

| # | Script | Demonstration | Chapter | Appendix |
|---|---|---|---|---|
| 1 | `demo1_lstm_cmapss.py` | LSTM remaining-useful-life prediction, NASA C-MAPSS | 2 | A |
| 2 | `demo2_cnn_cwru.py` | CNN bearing fault classifier, CWRU | 5 | B |
| 3 | `demo3_xai_shap_lime.py` | SHAP and LIME explainability, with concordance check | 5, 8 | C |
| 4 | `demo4_hydraulic_uci.py` | Multi-component hydraulic fault classification, UCI | 6, 11 | D |
| 5 | `demo5_data_quality.py` | Data quality degradation study, AI4I 2020 | 7 | E |

`prepare_data.py` downloads the four real datasets from their publishers (about 260 MB),
checks the NASA files by checksum and names the CWRU files the way demo 2 expects.

`make_fixtures.py` and `make_fixture.py` generate files with the same shapes. **They are
test fixtures, not data**, for checking that the code runs without a download.

```bash
python prepare_data.py --out ./data          # the real datasets
python make_fixtures.py --out-dir ./data     # or: C-MAPSS, CWRU, hydraulic fixtures
python make_fixture.py                       # AI4I 2020  (writes data/ai4i2020_fixture.csv)
```

---

## Setup

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Demonstrations 4 and 5 need only numpy, pandas, scikit-learn and matplotlib.
TensorFlow is required for 1, 2 and 3; `shap` and `lime` for 3. scikit-learn 1.2 is a
hard floor for Demonstration 5: `class_weight` on `HistGradientBoostingClassifier`
was added in that release, and the script refuses to run below it.

### Environment these scripts were verified in

| Component | Version | Needed for |
|---|---|---|
| Python | 3.13.18 (Linux x86-64) | all; 3.9+ should work |
| numpy | 2.5.3 | all |
| pandas | 3.0.5 | all |
| scipy | 1.18.1 | demo 2 (`.mat` loading) |
| scikit-learn | 1.9.1 | demos 4, 5 — `class_weight` on `HistGradientBoostingClassifier` needs ≥ 1.2 |
| matplotlib | 3.11.2 | all; Agg backend, headless |
| tensorflow | 2.21.0 (CPU) | demos 1, 2, 3 |
| shap | 0.54.1 | demo 3 |
| lime | current at Nov 2026 | demo 3 (package exposes no `__version__`) |

Random seed is 42 throughout and is recorded in every model card.

---

## What was run, and on what

All five demonstrations were run end to end on their **real public datasets** on
23 December 2026. The results are in `../results` and in the top-level README. Earlier
editions had run them only on synthetic stand-ins, which prove that code runs and can be
wrong about what it will find.

These are benchmarks: one simulation, two laboratory rigs and one synthetic table. They
are not evidence about equipment in service.

### Defects found, and fixed

From the first run on real data (Revision 4):

- **CWRU sampling rates.** The four healthy recordings are at 48 kHz, the fault recordings
  used here at 12 kHz. Mixed, they separate on sampling rate alone. `prepare_data.py`
  explains the evidence; the loader decimates files named `*_48k.mat`.
- **CWRU 99.mat** also contains recording 98. The loader now takes the right one.
- **The bearing split** could leave no healthy recording in the test set. Every class now
  appears in every part, and a second test holds out whole bearings.
- **SHAP against LIME.** The agreement rule compared contributions with slopes. LIME slopes
  are now converted to contributions first.
- **Demonstration 1's model card** called the last-window validation score comparable with
  the test score. Training engines run to failure, so its true answer is always zero.
- **Random label flips do not raise recall** on AI4I 2020, although an earlier edition said
  they could.

From the first verification pass:

1. The CWRU split failed ungracefully with too few recordings. It now falls back to a
   segment-level split **and warns** that the resulting metrics are optimistic and must
   not be used as validation evidence.
2. The Tier 2 gate originally checked fault-class recall alone, and passed a model with
   7% healthy-class recall — the alarm-flooding model Chapter 8 warns about. It now
   checks fault recall, fault precision *and* healthy-class recall, and fails such a
   model with a stated reason.
3. The degradation study contradicted a claim in an earlier draft of Chapter 7 about label
   noise. Its replacement did not survive the run on real data either; see above.

From the independent technical review (Revision 3). Each file carries a correction
notice naming its own defects; the ones that invalidated an artefact were:

4. **Demonstration 3's global SHAP summary aggregated along the TIME axis** and
   labelled the result in hertz, covering only 513 of 1,024 samples. It was the
   artefact offered as evidence that the model had learned fault physics, and it could
   not support that. The summary is now computed with KernelSHAP in band space. Band
   edges are now geometric, so BPFO and BPFI fall in different bands; under the
   previous linear 32-band split they fell in the same one.
5. **Demonstration 4 committed both leakage forms Chapter 7 §7.1 names as the most
   common** — a random split on a planned experimental sequence, and median imputation
   fitted before the split. The split is now by contiguous cycle block with a gap, the
   imputer is inside a `Pipeline`, and the random-split figure is reported beside the
   blocked one as the *leakage premium*. On the real data it reaches 71
   accuracy points on the accumulator, which is the point.
6. **Demonstration 5 priced every result at the 0.5 threshold** while Chapter 8 §8.4
   derives the operating point from the same cost parameters as ~2%. The threshold is
   now chosen on the validation split by minimising expected cost and applied unchanged
   to the test split; PR-AUC is reported as a threshold-free companion. Its two
   degradation regimes relied on row adjacency meaning time adjacency, on a dataset with
   no time axis, and its two label-noise arms used different denominators 30x apart.
   Both regimes are renamed for what they are, both arms share a denominator, the
   positive count is conserved, and every level is run over ten seeds with a confidence
   interval.
7. **Demonstration 2's defect-frequency markers sat on a raw FFT spectrum**, where
   early-stage defects do not appear. A squared-envelope spectrum on a long record is
   now computed and carries the markers. `BSF` was half CWRU's tabulated ball value;
   `BSF` (spin) and `BDF` (defect, 2x spin) are now both returned and named. A
   cross-condition hold-out is run when the load is derivable from the filenames.
8. **Demonstration 1's model card asserted that normalisation statistics were stored
   with the model**; they were never written. They are now in `scaler.json`, and the
   flag is set from whether the write succeeded. Validation and test metrics were not
   comparable and are now reported on both bases. The script now emits an 80%
   prediction interval, and the sensor-drift governance scenario that Chapter 2
   promised and the file did not contain now exists.

---

## Data

`prepare_data.py` does this for you. To do it by hand, download each from its source and
place it as shown.

| Dataset | Source | Expected location |
|---|---|---|
| NASA C-MAPSS | NASA Prognostics Data Repository | `data/cmapss/train_FD001.txt`, `test_FD001.txt`, `RUL_FD001.txt` |
| CWRU bearing | `engineering.case.edu/bearingdatacenter` | `data/cwru/*.mat` (12 kHz drive-end) |
| UCI hydraulic | `archive.ics.uci.edu/dataset/447` | `data/hydraulic/*.txt` including `profile.txt` |
| AI4I 2020 | `archive.ics.uci.edu/dataset/601` | `data/ai4i2020.csv` |

CWRU files are classified from their filenames. The loader matches `normal`/`baseline`,
`inner`/`ir`, `outer`/`or`, and `ball`/`b<digit>`; rename files if yours differ. A
trailing `_<digit>` is read as the motor load in horsepower and enables the
cross-condition hold-out. A further `_48k` marks a 48 kHz recording, which is decimated.

Two things the loader now refuses rather than absorbing silently. It will not mix
drive-end and fan-end recordings in one training set, because a drive-end baseline
against a fan-end fault file is separable on sensor channel alone. And the sampling
rate is an explicit `--sample-rate` argument: the CWRU archive contains both 12 kHz
and 48 kHz drive-end recordings, and reading a 48 kHz file as 12 kHz gets the time
axis and the frequency axis wrong by a factor of four without any error.

---

## Running

```bash
# 1 — RUL prediction, with prediction intervals and the sensor-drift scenario
python demo1_lstm_cmapss.py --data-dir data/cmapss --epochs 60

# 2 — bearing fault classification  (must run before demo 3)
python demo2_cnn_cwru.py --data-dir data/cwru --epochs 50 --sample-rate 12000

# 3 — explainability on the demo 2 model
python demo3_xai_shap_lime.py --demo2-dir outputs/demo2

# 4 — hydraulic multi-component classification, blocked split
python demo4_hydraulic_uci.py --data-dir data/hydraulic

# 5 — data quality degradation study, ten seeds per level
python demo5_data_quality.py --data data/ai4i2020.csv --n-seeds 10
```

Demonstration 3 is the slow one: KernelSHAP in band space evaluates the surrogate
thousands of times. `--global-sample` and `--study-sample` control how much of that
work is done; set `--study-sample 0` to skip the concordance-validity study.

Every script accepts `--out-dir` and `--help`.

---

## What to look at in the output

The scripts deliberately do **not** lead with accuracy. On imbalanced maintenance data
accuracy is uninformative: on AI4I 2020 a classifier that never predicts failure scores
96.6 per cent and detects nothing (Chapter 7, Section 7.1).

Look instead at:

- **`model_card.json` / `results.json`** — the registry entry, including the declared
  limitations. A model without stated limitations has not been assessed.
- **Per-class recall and precision** — the operational questions. Of the failures that
  occurred, how many were warned about? Of the alerts raised, how many were real?
- **The tier gate result** in demo 2. It checks fault-class recall *and* fault-class
  precision *and* healthy-class recall, because a recall-only gate is passed by a model
  that calls everything a fault — which produces the alert fatigue of Chapter 8.
- **The concordance check** in demo 3, which is EXPERIMENTAL and labelled so in the
  code. Where SHAP and LIME disagree beyond threshold the alert is flagged for review.
  It is a post-hoc, sampled control, not an alert-time gate: KernelSHAP takes minutes,
  and Table 8.1 says so. `concordance_study.json` tests whether concordance predicts
  correctness at all; if the AUC is at chance, Chapter 8's own instruction is to
  abandon the rule.
- **`additivity_residual`** in demo 3's decision record. A large residual means the
  SHAP sample budget was too small and the attribution does not belong in an audit
  trail.
- **The degradation curves** in demo 5, which show the MECHANISM by which data defects
  destroy recall. They do not calibrate the Chapter 7 §7.2 composite score, and
  §7.2's PROVISIONAL HEURISTIC box governs on that point.
- **`leakage_premium_accuracy`** in demo 4, the accuracy a random split buys over a
  blocked one on sequenced rig data.
- **`cross_condition_experiment`** in demo 2's model card. In-distribution CWRU
  accuracy is high for almost any architecture and is evidence of nothing about
  transfer.

---

## Reproducibility

Every script fixes a random seed and records it. Demo 3 additionally records the LIME
seed inside the decision record, because LIME is not deterministic: a comparative study
scored it zero on the identity axiom against SHAP's 100 per cent, meaning two runs on
the same input can give different explanations (Chapter 8, Section 8.2). An explanation
whose seed was not recorded cannot be placed in an audit trail.

Exact numerical reproduction across machines is not guaranteed — GPU non-determinism,
BLAS ordering and library versions all contribute. Record the environment alongside the
model card if you need bit-level reproducibility.

---

## Limitations you should read before citing any result

1. **Benchmark datasets are not field data.** C-MAPSS is simulated; CWRU and UCI
   hydraulic are test rigs with seeded faults; AI4I 2020 is synthetic. Real assets
   degrade progressively, fail in compound modes, and are instrumented worse. High
   benchmark performance is not evidence of field performance, and transfer must be
   validated on target-domain data before any deployment above Tier 3.

2. **These are teaching implementations.** They are written to be read, with the
   governance reasoning in the comments. They are not optimised, not hardened, and not
   production code.

3. **No model here is validated for production use.** Each model card records this.

4. **The cost parameters are illustrative.** Demo 5 uses a 50:1 false-negative to
   false-positive ratio from the Chapter 8 worked logic, which sets the operating
   point at a 2% predicted failure probability. Substitute your own figures, agreed
   with finance, before drawing any economic conclusion — the threshold moves with
   them, and so does every cost number.

5. **No demonstration is validated for uncertainty.** Demo 1 emits an 80% prediction
   interval and reports its realised coverage. On FD001 that coverage is 45%, far below
   nominal, which is the correct reading of an over-confident model and is exactly why
   the number is reported rather than the interval alone. A banded escalation may not
   be driven by an interval whose coverage has not been checked.

6. **Order tracking and envelope analysis are named in Chapter 7 §7.3 and only
   partly used.** Demo 2 now computes an envelope spectrum. No demonstration performs
   order tracking, so none of the models is speed-invariant — which matters on CWRU,
   whose load conditions differ in shaft speed as well as load.

7. **No non-ML baseline is computed.** The first question a Model Review Committee
   should ask is whether the model beats what the organisation already does: the
   existing alarm limits, the ISO 20816 vibration zones, an oil-analysis trend, or a
   competent analyst reading an envelope spectrum. None of these demonstrations
   answers it, and Table 8.3 now requires that it be answered.

---

## Licence and attribution

The code in this directory accompanies the book and may be used and adapted with
attribution. The datasets are **not** covered by that permission and carry their own
terms — AI4I 2020 is CC BY 4.0; the others have their own conditions. Cite the dataset
authors, not this codebook, when you report results derived from their data.
