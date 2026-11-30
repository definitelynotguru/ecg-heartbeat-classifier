<p align="center">
  <img src="docs/figures/v5_hero_dither.png" alt="ECG Heartbeat Classifier v5 Bayer 8x8 dithered hero banner" width="100%"/>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-6BA68E?style=flat-square" alt="MIT License"/></a>
  <a href="https://github.com/definitelynotguru/ecg-heartbeat-classifier/actions/workflows/ci.yml"><img src="https://github.com/definitelynotguru/ecg-heartbeat-classifier/actions/workflows/ci.yml/badge.svg" alt="CI"/></a>
  <img src="https://img.shields.io/badge/python-3.11%2B-EAE7DF?style=flat-square&labelColor=111417" alt="Python 3.11+"/>
  <img src="https://img.shields.io/badge/pytorch-CPU--first-D49A4A?style=flat-square&labelColor=111417" alt="PyTorch CPU-first"/>
  <img src="https://img.shields.io/badge/params-9%2C466%20%2B%207%2C684-7B9EC4?style=flat-square&labelColor=111417" alt="9,466 + 7,684 parameters"/>
  <img src="https://img.shields.io/badge/tests-47%20passed-6BA68E?style=flat-square&labelColor=111417" alt="47 tests passed"/>
</p>

> **Research disclaimer:** This is a beat-level machine learning research project built on pre-annotated PhysioNet recordings. It is **not** a clinically validated diagnostic system and cannot replace a cardiologist.

---

## 1. What this project does

A 24-hour Holter monitor records roughly **100,000 heartbeats** per person. Many public ECG ML repos randomly shuffle beats from the same patient into both train and test splits, so the model memorizes that person's QRS shape instead of learning real arrhythmia structure.

This repository builds a **tiny, honest, CPU-first 1D CNN** evaluated strictly on **unseen patients** across **three unseen hospital cohorts** (`1,013,838` unseen beats, `132` unseen subjects):

- **Tiny and fast:** `9,466`-parameter beat encoder (`ECGCNN1D`) plus an optional `7,684`-parameter strictly causal 31-beat TCN (`CausalBeatTCN`). Single-beat CPU latency is **`0.075 ms`** (`torch.set_num_threads(1)`).
- **Strictly causal features:** Every beat is paired with its **causal 32-beat patient-template residual** `(beat - running_median_template)`, 6 patient-normalized RR timing ratios, and 3 template-residual scalars.
- **Three separated operating modes:** Reference-peak cold-start, 5-minute labeled patient enrollment, and end-to-end detected-QRS streaming are benchmarked independently so results are never conflated.
- **Permanent non-DL anchor:** Includes a 27-feature handcrafted `HistGradientBoostingClassifier` baseline on the same training splits so every neural network claim is tested against a strong tabular model.
- **Mobile-ready dashboard:** Dark Swiss-editorial Streamlit app (`app.py`) with a live Bayer 4x4 dithered ECG oscilloscope, 1D Grad-CAM beat explorer, and single-beat inference demo.

---

## 2. Architecture & data protocol

<p align="center">
  <img src="docs/figures/v5_architecture_modes_dither.png" alt="Unified 1D CNN + Causal TCN architecture and three separated operating modes in Bayer 8x8 dither" width="100%"/>
</p>

### Signal pipeline and AAMI classes
Recordings are resampled to `360 Hz`, bandpass-filtered (`0.5 to 40 Hz`, zero-phase `sosfiltfilt` offline; one-pass causal `sosfilt` for streaming), and sliced into **256-sample windows** (`90` pre-R, `166` post-R; streaming uses `90` pre-R and `18` post-R = `50 ms` with zero `post_rr`). Beats map to four ANSI/AAMI EC57 classes:

| Class | Meaning | PhysioNet symbols | Held-out `DS2_strict` beats |
| :---: | :--- | :--- | ---: |
| **`N`** | Normal or bundle-branch beat | `N, L, R, e, j` | 42,180 |
| **`S`** | Supraventricular ectopic (early upper-chamber beat) | `A, a, J, S` | 1,782 |
| **`V`** | Ventricular ectopic (PVC / wide lower-chamber beat) | `V, E` | 3,201 |
| **`F`** | Fusion (normal and ventricular beats firing together) | `F` | 387 |

> **Why 4 classes instead of 5?** Dropping the 4 paced MIT-BIH records (`102, 104, 107, 217`) per EC57 leaves only `15` unknown/paced (`Q`) beats across all 44 records, which is too few to train or evaluate reliably. Every excluded beat is logged in `data/metadata/dataset_audit.json`.

### Zero-leakage patient splits
Classic MIT-BIH splits put record `201` in train and `202` in test even though both belong to the same patient. Our `strict_inter_patient` split keeps `201` and `202` together in train and enforces **0 shared subjects** across all partitions:

| Cohort | Role | Records | Unique subjects | Total beats | N | S | V | F |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **MIT-BIH Train** | Train | 18 | 17 | 41,128 | 37,312 | 421 | 3,009 | 386 |
| **MIT-BIH Validation** | Thresholds & early stop | 5 | 5 | 12,001 | 10,596 | 578 | 798 | 29 |
| **SVDB (`128 -> 360 Hz`)** | Cross-DB train addition | 78 | 78 | 184,436 | 162,276 | 12,196 | 9,941 | 23 |
| **MIT-BIH `DS2_strict`** | Held-out test | 21 | 21 | 47,550 | 42,180 | 1,782 | 3,201 | 387 |
| **INCART (`257 -> 360 Hz`)** | External test | 75 | 32 | 175,806 | 153,620 | 1,959 | 20,008 | 219 |
| **EDB (`250 -> 360 Hz`)** | Exploratory external test* | 90 | 79 | 790,482 | 784,566 | 1,095 | 4,467 | 354 |

*\*Protocol disclosure: No weights, hyperparameters, or thresholds were trained or tuned on EDB. Because EDB was inspected across Wave 3/4 models, we label it an **exploratory external cohort** rather than a permanently untouched final test set.*

---

## 3. Cold-start benchmark (reference peaks, zero patient labels)

<p align="center">
  <img src="docs/figures/v5_coldstart_benchmark_dither.png" alt="Cross-hospital cold-start benchmark vs permanent handcrafted HGB baseline in Bayer 8x8 dither" width="100%"/>
</p>

All cross-DB models below are trained on `MIT-BIH Train + SVDB` and evaluated with **raw argmax** (no 5-patient threshold overfitting):

| Model (cold-start, reference peaks) | Params | `DS2_strict` MCC / MF1 | `INCART` MCC / MF1 | Exploratory `EDB` MCC / MF1 | Key strength / tradeoff |
| :--- | ---: | ---: | ---: | ---: | :--- |
| Majority baseline (always `N`) | 0 | `0.000 / 0.235` | — | — | Floor (`88.7%` acc) |
| v1 CNN (morphology only) | 9,300 | `0.290 / 0.359` | — | — | No RR or template context |
| **CNN 3.1** (+causal template + RR) | 9,466 | `0.708 / 0.561` | `0.779 / 0.621` | `0.586 / 0.491` | Cuts `V -> S` FPs 72% |
| **TCN 3.2** (+causal 31-beat head) | 17,150 | `0.689 / 0.561` | `0.785 / 0.565` | `0.484 / 0.418` | Strong on MIT-BIH; overfits rhythm on EDB |
| **Mean Ensemble 4.1** (`0.5 CNN + 0.5 TCN`) | 17,150 | **`0.716`** / `0.562` | `0.823 / 0.622` | **`0.618`** / `0.487` | Best DL MCC on `DS2` & `EDB` (`99.11%` acc) |
| **Fusion Synth 4.2** (same-rec `N/V` blend) | 9,466 | `0.700` / **`0.613`** *(3-seed: `0.591±0.024`)* | `0.823 / 0.644` *(3-seed: `0.614±0.042`)* | `0.549` / **`0.513`** | Only model lifting `F` Se (`31.2±2.7%` DS2, `12.1%` EDB) |
| **Causal Streaming 4.3** (raw `sosfilt`, 50 ms) | 9,454 | `0.678 / 0.583` | `0.849 / 0.614` | `0.400 / 0.368` | Zero `post_rr` lookahead; drops on ischemic ST-T |
| **Handcrafted HGB Baseline** (27 features) | Trees | **`0.717`** / `0.546` | **`0.889 / 0.659`** | — | **Statistically beats CNN 3.1 on INCART** |

### Paired patient-level bootstrap 95% CIs (1,000 paired subject resamples)

| Comparison (`B - A`) | Cohort (subjects) | `ΔMCC` (95% paired CI, `P(B>A)`) | `ΔMacro F1` (95% paired CI, `P(B>A)`) |
| :--- | :--- | :--- | :--- |
| **HGB Baseline - CNN 3.1** | `INCART` (32) | **`+0.110 [+0.031, +0.178]`** *(excludes 0)* | `+0.038` |
| **Ensemble 4.1 - CNN 3.1** | `INCART` (32) | **`+0.044 [+0.001, +0.082]`** (`0.98`, excludes 0) | `+0.001 [-0.018, +0.020]` (`0.60`) |
| **Ensemble 4.1 - TCN 3.2** | `EDB` (79) | **`+0.134 [+0.078, +0.189]`** (`1.00`, excludes 0) | **`+0.069 [+0.046, +0.092]`** (`1.00`) |
| **TCN 3.2 - CNN 3.1** | `EDB` (79) | **`-0.102 [-0.183, -0.020]`** (`0.01`, regresses) | **`-0.073 [-0.106, -0.037]`** (`0.00`) |
| **Fusion 4.2 - CNN 3.1** | `EDB` (79) | `-0.037 [-0.080, +0.015]` (`0.07`) | **`+0.022 [+0.005, +0.039]`** (`1.00`, excludes 0) |

---

## 4. Beyond cold-start: enrollment, review budget & real causal QRS

<p align="center">
  <img src="docs/figures/v5_operating_modes_dither.png" alt="Wave 5 operating modes: 5-minute enrollment, 5% review budget, and end-to-end causal QRS streaming in Bayer 8x8 dither" width="100%"/>
</p>

Three empirical findings from Wave 5 separate cold-start ceilings from practical deployment workflows:

| Operating Mode | Cohort | Macro F1 | MCC | `S` Se / +P | `S FP/h` | Paired 95% CI / Latency |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **5-Min Labeled Enrollment** (eval `>5 min`) | `DS2_strict` (21 pts) | **0.839** *(cold 0.558)* | **0.909** *(cold 0.698)* | **85.2% / 90.5%** | **15.7** *(cold 57.7)* | **`ΔMCC = +0.211 [+0.056, +0.408]`** (`P=1.00`) |
| **5-Min Labeled Enrollment** (eval `>5 min`) | `INCART` (32 pts) | **0.720** *(cold 0.625)* | **0.924** *(cold 0.778)* | **92.8% / 80.4%** | **12.0** *(cold 58.6)* | **`ΔMCC = +0.146 [+0.084, +0.198]`** (`P=1.00`) |
| **5% Review Budget** (`Fusion 4.2` exact @ 5%) | `DS2` / `INCART` / `EDB` | — | **0.770 / 0.891 / 0.804** | `S +P`: **56.3% / 61.5% / 64.7%** | **44.0 / 37.8 / 6.0** | Frozen val-5% thr routes 7.7% / 8.0% / 4.4% |
| **End-to-End Causal QRS + Stream CNN** | `DS2_strict` (21 pts) | `0.567` *(joint `0.547`)* | 0.616 *(ref 0.678)* | 12.5% / 25.2% | 62.5 *(incl. spurious)* | Prefix-causal QRS `96.1% / 99.7%`, p95 **`72.3 ms`** |
| **End-to-End Causal QRS + Stream CNN** | `INCART` (32 pts) | `0.528` *(joint `0.430`)* | 0.677 *(ref 0.849)* | 67.8% / 14.6% | 207.7 *(incl. spurious)* | QRS `84.0% / 95.5%`, p95 **`79.0 ms`** *(+3.89 ms resamp)* |

- **5-minute labeled enrollment is the biggest real lever:** Freezing the CNN backbone and running 25 steps of L2-SP head-only tuning on each patient's first 5 minutes (~30 ms/patient on CPU) cuts `S` false alarms per hour by **73% on DS2** and **80% on INCART**, strictly evaluated on beats after minute 5.
- **5% human review triage lifts `S` precision without retraining:** Routing the top 5% highest-entropy beats to review pushes accepted `S` positive predictivity to `56.3%` (DS2), `61.5%` (INCART), and `64.7%` (EDB, `6.0 S FP/h`).
- **Real online QRS detection exposes the true streaming bottleneck:** Removing reference R-peaks and running a strictly causal online Pan-Tompkins detector (`src/ecg_classifier/data/causal_qrs.py`) achieves `72.3 ms` p95 sample-to-decision latency, while exposing a `-0.062` MCC drop on DS2 and `-0.172` on INCART (driven by cross-scanner QRS recall dropping to `84.1%`).

---

## 5. Engineering speedups, methodology & honest limits

<p align="center">
  <img src="docs/figures/v5_engineering_audit_dither.png" alt="12.2x CPU inference speedup via single-thread PyTorch and Fusion morphology validation in Bayer 8x8 dither" width="100%"/>
</p>

- **12.2× CPU inference speedup (`Explain the Number`):** On a `9.5k`-parameter 1D CNN, default 8-thread OpenMP barrier synchronization costs far more than the convolution math. Setting `torch.set_num_threads(1)` on CPU cut single-beat latency from `0.916 ms` to **`0.075 ms`**, sped up `bs=512` training **1.85×** (`367.9 ms -> 198.5 ms/step`), and cut `pytest` wall time from `8.50s` to **`3.40s`**.
- **Fusion synthesis vs. oversampling control:** A matched `+2,000` simple `F` oversampling + Gaussian/shift jitter control overfit validation (`val_f1 0.681`) and collapsed to **`0.0%` `F` Se** (`0.556` MF1) on unseen `DS2_strict` patients. Same-record `N/V` blending aligns with real `F` morphology (`template_corr` mean `0.713` vs real `F` `0.720`, real `N` `0.923`, real `V` `0.358`) and holds **`31.2% ± 2.7%` `F` Se** across 3 seeds.
- **Single-patient concentration in `DS2_strict`:** Record `232` holds `1,382 / 1,782` `S` beats and Record `213` holds `362 / 387` `F` beats. Excluding `232` and `213`, Cross-DB `S` sensitivity jumps to **`80.9%`**.
- **Apparent `S FP/h` exposure:** False-alarm-per-hour metrics use annotated beat span `(max(t_R) - min(t_R)) / 3600` per record and represent apparent research alarm rates, not clinically validated continuous Holter alarm rates.

---

## 6. Quickstart (runs on any CPU)

```bash
git clone https://github.com/definitelynotguru/ecg-heartbeat-classifier.git
cd ecg-heartbeat-classifier
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Run the pipeline end to end:

```bash
# 1. Download MIT-BIH, audit, filter, extract causal RR + template features, and cache splits
python scripts/prepare_data.py --config configs/default.yaml

# 2. Train Wave 3.1 (9,466-param template-residual 1D CNN) and evaluate on DS2_strict
python scripts/train.py --config configs/default.yaml
python scripts/evaluate.py --config configs/default.yaml --n-bootstrap 1000

# 3. Cross-database (SVDB + INCART), Causal TCN, Mean Ensemble, Fusion Synth & Causal Streaming
python scripts/prepare_external_dbs.py
python scripts/train_cross_db.py
python scripts/train_wave3_sequence.py
python scripts/evaluate_ensemble.py
python scripts/train_wave4_fusion.py
python scripts/validate_fusion_morphology.py
python scripts/train_wave4_streaming.py
python scripts/evaluate_edb.py
python scripts/evaluate_paired_cis.py

# 4. Wave 5: Alarm rates + 5% review budget, 5-min enrolled mode + HGB baseline, end-to-end causal QRS
python scripts/evaluate_wave5_alarms.py
python scripts/evaluate_wave5_enrolled_and_hgb.py
python scripts/evaluate_wave5_causal_qrs.py

# 5. Launch the mobile-ready interactive dashboard
streamlit run app.py
```

Verify everything locally:

```bash
pytest -v                       # 47 unit tests (splits, AAMI, prefix-causal QRS/sosfilt, DemoEngine, paired bootstrap, alarms, enrollment)
python scripts/smoke_test.py    # End-to-end load -> train -> checkpoint -> predict check
```

---

## 7. Project layout

```text
ecg-heartbeat-classifier/
├── app.py                     # Mobile-ready dark Streamlit dashboard + live Bayer 4x4 ECG oscilloscope
├── configs/default.yaml       # Reproducible hyperparameters, split mode, and paths
├── docs/figures/              # Bayer 8x8 Swiss-editorial plates (generated by scripts/render_v5_visuals.py)
├── src/ecg_classifier/
│   ├── data/                  # WFDB I/O, AAMI mapping, splits, causal sosfilt/QRS/RR/template, fusion synthesis
│   ├── models/                # ECGCNN1D (9,466p), CausalBeatTCN (7,684p), permanent HGB baseline
│   ├── training/              # Training loops, focal/sqrt-inverse losses, 5-min L2-SP patient enrollment
│   ├── evaluation/            # EC57 metrics, S FP/h & review budget, patient & paired bootstrap CIs
│   └── inference/             # Single-thread CPU predictor (0.075 ms/beat) + 1D Grad-CAM
├── scripts/                   # Reproducible train, evaluate, audit, and visual-rendering scripts
├── tests/                     # 47 automated pytest checks
├── RESEARCH.md                # Full biomedical & ML literature review
└── IMPLEMENTATION_PLAN.md     # Engineering spec and data contracts
```

## License

Released under the [MIT License](LICENSE). PhysioNet datasets (`MIT-BIH`, `SVDB`, `INCART`, `EDB`) remain subject to their original PhysioNet Open Data Commons Attribution licenses.
