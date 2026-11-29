<p align="center">
  <img src="docs/figures/hero_specimen.png" alt="ECG Heartbeat Classifier Bayer 8x8 editorial specimen banner" width="100%"/>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-5EA896?style=flat-square" alt="MIT License"/></a>
  <img src="https://img.shields.io/badge/python-3.11%2B-EAE6DF?style=flat-square&labelColor=141615" alt="Python 3.11+"/>
  <img src="https://img.shields.io/badge/pytorch-CPU--first-D49A4A?style=flat-square&labelColor=141615" alt="PyTorch CPU-first"/>
  <img src="https://img.shields.io/badge/params-9%2C300-9B85B0?style=flat-square&labelColor=141615" alt="9,300 parameters"/>
  <img src="https://img.shields.io/badge/tests-17%20passed-5EA896?style=flat-square&labelColor=141615" alt="17 tests passed"/>
</p>

> **Research disclaimer:** This is a beat-level machine learning research project built on pre-annotated MIT-BIH recordings. It is **not** a medical device and cannot diagnose patients or replace a cardiologist.

---

## What is this project?

Every 24-hour heart monitor (Holter) records roughly **100,000 heartbeats** per person. Reading them by hand is slow, and most public ECG ML demos cheat by shuffling beats from the same patient into both training and test sets. When a model sees the same person in both sets, it memorizes that person's heartbeat shape instead of learning real arrhythmia patterns.

This project builds a **small, honest, CPU-first 1D CNN** that classifies single heartbeats on **completely unseen patients**:

- **Fast & tiny:** `9,300` trainable parameters (~37 KB), running at **`0.99 ms` per beat on a standard CPU**.
- **Zero patient leakage:** Train, validation, and test splits share **0 people** — including keeping MIT-BIH records `201` and `202` (same patient) in the same split.
- **Honest numbers:** Tested once on 21 unseen patients (`47,550` beats) with 1,000-resample patient-level bootstrap confidence intervals and 1D Grad-CAM explanations.
- **Interactive dashboard:** A mobile-ready dark Streamlit app (`app.py`) with a live Bayer 4x4 dithered ECG oscilloscope, beat explorer, and single-beat inference demo.

---

## How it works (30-second overview)

<p align="center">
  <img src="docs/figures/pipeline_architecture.png" alt="Signal preprocessing and 1D CNN architecture diagram" width="100%"/>
</p>

### 1. Clean the signal (no leakage)
We download the official [MIT-BIH Arrhythmia Database](https://physionet.org/content/mitdb/1.0.0/) (360 Hz), drop the 4 paced recordings (`102, 104, 107, 217`), and always pick the **MLII** lead (even on record `114`, where MLII is channel 1 instead of channel 0). Each recording is filtered (`0.5–40 Hz` zero-phase Butterworth) to strip baseline drift and electrical noise, then sliced into **256-sample windows** (`90` samples before the R-peak, `166` samples after — ~711 ms total). Each beat is z-scored on its own so no test-set statistics ever leak into training.

### 2. Map beats into 4 AAMI groups

| Group | What it means | MIT-BIH symbols | Held-out test beats |
| :---: | :--- | :--- | ---: |
| **`N`** | Normal or bundle-branch beat | `N, L, R, e, j` | 42,180 |
| **`S`** | Supraventricular ectopic (early beat from upper chambers) | `A, a, J, S` | 1,782 |
| **`V`** | Ventricular ectopic (PVC / wide abnormal beat from lower chambers) | `V, E` | 3,201 |
| **`F`** | Fusion (a normal beat and ventricular beat firing together) | `F` | 387 |

> **Why 4 classes instead of 5?** After dropping the 4 paced records per ANSI/AAMI EC57, only `15` unknown/paced (`Q`) beats remain across all 44 records — too few to train or evaluate reliably. Every excluded `Q` beat and `2,991` non-beat markers are still counted in `data/metadata/dataset_audit.json`.

### 3. Split strictly by patient
Most papers use the classic de Chazal split, which accidentally puts record `201` in train and record `202` in test — even though both recordings are the **same 68-year-old patient**. Our `strict_inter_patient` split keeps `201` and `202` together in train:

| Partition | Records | Unique people | Total beats | N | S | V | F |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Train** | 18 | 17 | 41,128 | 37,312 | 421 | 3,009 | 386 |
| **Validation** | 5 | 5 | 12,001 | 10,596 | 578 | 798 | 29 |
| **Held-out Test (`DS2_strict`)** | 21 | 21 | 47,550 | 42,180 | 1,782 | 3,201 | 387 |

### 4. Handle severe class imbalance
Over **90%** of beats are `N`. A standard loss function can ignore rare classes and still look "90% accurate." We tested 5 imbalance and filtering setups strictly on the validation set (`scripts/ablate.py`) before touching test data, and selected **inverse-frequency class weights** computed from training counts only (`[N: 0.020, S: 1.784, V: 0.250, F: 1.946]`).

---

## Honest results on 21 unseen patients

<p align="center">
  <img src="docs/figures/split_and_results_dither.png" alt="Held-out model comparison and per-class results in Bayer dither" width="100%"/>
</p>

### Model comparison (held-out `DS2_strict`, 47,550 beats)

| Model | Accuracy | Macro F1 | Balanced Acc | MCC |
| :--- | ---: | ---: | ---: | ---: |
| **ECGCNN1D (9,300 params)** | 74.3% | **0.359** | **0.430** | **0.290** |
| Logistic Regression (balanced) | 54.9% | 0.330 | 0.411 | 0.148 |
| Majority Baseline (always predict `N`) | 88.7% | 0.235 | 0.250 | 0.000 |

- **95% patient-level bootstrap CIs for `ECGCNN1D`:** Macro F1 `[0.280, 0.425]`, Balanced Acc `[0.387, 0.485]`, MCC `[0.078, 0.515]`.
- **Where the 1D CNN shines:** Ventricular ectopic (`V`) beats have a distinct wide shape, so the model catches **`92.6%` of unseen `V` beats** at **`90.8%` specificity** (`F1 = 0.578`).
- **Where a single-beat CNN struggles (and why):** `S` recall is `2.6%` (`F1 = 0.013`) and `F` recall is `0.3%` (`F1 = 0.002`). Supraventricular (`S`) beats look almost identical to normal beats in shape — doctors spot them by **timing** (they arrive early), which a single-beat cutout cannot see. Fusion (`F`) beats are concentrated in single patients (`362` of `387` test `F` beats come from record `213` alone).

### Confusion matrix & 1D Grad-CAM explanations

<table>
  <tr>
    <td width="46%"><img src="docs/figures/confusion_matrix.png" alt="Held-out confusion matrix"/></td>
    <td width="54%"><img src="docs/figures/correct_examples.png" alt="1D Grad-CAM waveform explanations"/></td>
  </tr>
  <tr>
    <td align="center"><sub>Held-out confusion matrix (counts + recall %)</sub></td>
    <td align="center"><sub>1D Grad-CAM highlighting which parts of the beat drove each prediction</sub></td>
  </tr>
</table>

---

## Quickstart (runs on any CPU)

```bash
git clone https://github.com/definitelynotguru/ecg-heartbeat-classifier.git
cd ecg-heartbeat-classifier
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Run the full pipeline end to end:

```bash
# 1. Download, audit, filter, cut beats, and cache splits
python scripts/prepare_data.py --config configs/default.yaml

# 2. Train the 9,300-param 1D CNN on CPU (~2 min)
python scripts/train.py --config configs/default.yaml

# 3. Evaluate once on the 21 unseen test patients + generate all 8 charts
python scripts/evaluate.py --config configs/default.yaml --n-bootstrap 1000

# 4. Launch the mobile-ready interactive dashboard
streamlit run app.py
```

Run tests & smoke check:

```bash
pytest -v                       # 17 unit tests (splits, AAMI, filtering, model, metrics)
python scripts/smoke_test.py    # End-to-end load -> train -> checkpoint -> predict check
```

---

## Project layout

```text
ecg-heartbeat-classifier/
├── app.py                     # Mobile-friendly dark Streamlit dashboard + Bayer dither hero
├── configs/default.yaml       # Single source of truth for splits, filter, and training settings
├── src/ecg_classifier/
│   ├── data/                  # WFDB download, MLII lead selection, AAMI map, strict splits, cache
│   ├── models/cnn1d.py        # 9,300-parameter PyTorch 1D CNN (raw logits)
│   ├── training/              # Training loop, class weights, early stopping, checkpoints
│   ├── evaluation/            # Metrics, baselines, patient bootstrap CIs, matplotlib charts
│   └── inference/             # Single-beat CPU predictor + 1D Grad-CAM attribution
├── scripts/                   # CLI entry points (prepare_data, ablate, train, evaluate, smoke_test)
├── tests/                     # 17 automated pytest checks
├── RESEARCH.md                # Full biomedical & ML literature review
└── IMPLEMENTATION_PLAN.md     # Engineering spec and data contracts
```

---

## Known limitations & clear next steps

1. **Add RR-interval timing features** (time to previous/next beat and local heart-rate ratio) — this is the single biggest upgrade for `S` and `F` beat detection.
2. **Pre-annotated R-peaks only** — inference expects an already-cut 256-sample beat at 360 Hz (no standalone QRS detector bundled).
3. **Single-lead (MLII) input** — adding the second precordial lead in MIT-BIH would give extra spatial context for fusion and ventricular beats.

---

## License & references

- **Code:** [MIT License](LICENSE)
- **Dataset:** MIT-BIH Arrhythmia Database via PhysioNet ([ODC-By 1.0](https://physionet.org/content/mitdb/1.0.0/))
- **Key papers:** Moody & Mark (2001, *IEEE EMBM*) · ANSI/AAMI EC57 · de Chazal et al. (2004, *IEEE TBME*) · Luz et al. (2016, *CMPB*) · See [`RESEARCH.md`](RESEARCH.md) for full citations and methodology notes.
