# PM-GOV demonstrations

The working companion to *From Failure Prediction to Maintenance Governance: A Practical AI
Framework for Automotive and Heavy Machinery Reliability*.

**Open the app: https://sam-ayodeji.github.io/pm-gov-demos/**

Five machine-learning demonstrations from the book, plus a governance agent that uses them.
The trained models run in the reader's browser. There is no server, no sign-in and no build
step, and nothing the reader does leaves the page.

| Page | What you can do | Book |
|---|---|---|
| Remaining life | Step an engine through its life, make a sensor drift, watch 100 engines react | Ch. 2, App. A |
| Bearings | Read a vibration recording, add noise, check the Tier 2 gate | Ch. 5, App. B |
| Explanations | Compare SHAP with LIME, change a frequency band and see if the answer flips | Ch. 5 and 8, App. C |
| Hydraulics | Diagnose four components, switch sensors off, compare two ways of testing | Ch. 6, App. D |
| Data quality | Damage the training data, move costs and thresholds, read the bill | Ch. 7, App. E |
| Governance agent | Run a situation from sensor check to drafted work order, then approve or refuse it | Ch. 4 and 8 |

## Results, measured on the real public datasets

| Demonstration | Result | What governance reads |
|---|---|---|
| 1. LSTM, NASA C-MAPSS FD001 | RMSE 13.5 cycles over 100 unseen engines | 60% of estimates run late; the 80% interval holds 45% of the time |
| 2. CNN, CWRU bearings | 93% accurate on new recordings | Fails the Tier 2 gate. On bearings it never met it finds 36% of inner-race and 3% of outer-race faults |
| 3. SHAP and LIME | 16 of 40 test windows could be compared | Agreement ranked right above wrong 88% of the time, on only 4 wrong answers: not enough to validate the rule |
| 4. Random forests, UCI hydraulics | Accumulator model: 98% with cycles shuffled | 28% on a block of cycles kept back |
| 5. Gradient boosting, AI4I 2020 | Finds 89% of failures on clean data | 89% after losing 10% of rows at random, 52% when most failure records are among them |

These are benchmark results: one simulation, two laboratory rigs and one synthetic table.
They are not evidence about equipment in service, and no model here is approved for use on it.

## The agent

It is rule-based. It uses no language model, so the same situation always gives the same
steps. On each turn it looks at what it knows, picks one tool, reads the result and plans
again (`plan()` in `docs/js/agent.js`). It drafts; it cannot act. Every run ends with a
person approving, changing or refusing, and an override needs a reason.

## Layout

```
docs/       the web app (served by GitHub Pages from this folder)
codebook/   the five Python demonstrations; Appendices A to E of the book describe them
export/     turns trained models into the JSON files the app reads
results/    model cards and metrics from the runs above
tests/      checks that the browser gives the same answers as Python
```

## Run it

```bash
cd docs && python3 -m http.server      # then open http://localhost:8000
node tests/parity.mjs                  # from the repository root; needs Node 18 or later
```

To train everything again:

```bash
pip install -r codebook/requirements.txt
python codebook/prepare_data.py --out data          # about 260 MB from the publishers
python codebook/demo1_lstm_cmapss.py   --data-dir data/cmapss    --out-dir outputs/demo1
python codebook/demo2_cnn_cwru.py      --data-dir data/cwru      --out-dir outputs/demo2
python codebook/demo3_xai_shap_lime.py --demo2-dir outputs/demo2 --out-dir outputs/demo3
python codebook/demo4_hydraulic_uci.py --data-dir data/hydraulic --out-dir outputs/demo4
python codebook/demo5_data_quality.py  --data data/ai4i2020.csv  --out-dir outputs/demo5
python export/export_demo1.py   --run outputs/demo1 --data data/cmapss
python export/export_demo2_3.py --run2 outputs/demo2 --run3 outputs/demo3 --data data/cwru
python export/export_demo4.py   --run outputs/demo4 --data data/hydraulic
python export/export_demo5.py   --run outputs/demo5 --data data/ai4i2020.csv
python export/export_summary.py
```

## Data

The full datasets are not in this repository. `docs/data` holds what the app needs to run:
the trained weights, the 14 sensor channels of the 100 FD001 test engines, about 0.7 seconds
of each held-out bearing recording, features of the kept-back hydraulic cycles, and model
scores for AI4I 2020.

- **C-MAPSS FD001.** Saxena and Goebel (2008), Turbofan Engine Degradation Simulation Data Set, NASA Ames Prognostics Data Repository.
- **Bearing data.** Case Western Reserve University Bearing Data Center.
- **Hydraulic systems.** Helwig, Pignanelli and Schütze (2015), doi:10.24432/C5CW21, CC BY 4.0.
- **AI4I 2020.** Matzka (2020), doi:10.24432/C5HS5C, CC BY 4.0.

Fonts: Carlito and EB Garamond, SIL Open Font License (`docs/fonts`).

The code may be used and adapted with attribution. The datasets keep their own terms.
