<p align="center">
  <img src="docs/figures/hero_specimen.png" alt="ECG Heartbeat Classifier Bayer 8x8 editorial specimen banner" width="100%"/>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-5EA896?style=flat-square" alt="MIT License"/></a>
  <a href="https://github.com/definitelynotguru/ecg-heartbeat-classifier/actions/workflows/ci.yml"><img src="https://github.com/definitelynotguru/ecg-heartbeat-classifier/actions/workflows/ci.yml/badge.svg" alt="CI"/></a>
  <img src="https://img.shields.io/badge/python-3.11%2B-EAE6DF?style=flat-square&labelColor=141615" alt="Python 3.11+"/>
  <img src="https://img.shields.io/badge/pytorch-CPU--first-D49A4A?style=flat-square&labelColor=141615" alt="PyTorch CPU-first"/>
  <img src="https://img.shields.io/badge/params-9%2C466%20%2B%207%2C684-9B85B0?style=flat-square&labelColor=141615" alt="9,466 + 7,684 parameters"/>
  <img src="https://img.shields.io/badge/tests-45%20passed-5EA896?style=flat-square&labelColor=141615" alt="45 tests passed"/>
</p>

> **Research disclaimer:** This is a beat-level machine learning research project built on pre-annotated PhysioNet recordings. It is **not** a medical device and cannot diagnose patients or replace a cardiologist.

---

## What is this project?

Every 24-hour heart monitor (Holter) records roughly **100,000 heartbeats** per person. Most public ECG ML demos shuffle beats from the same patient into both training and test sets, so the model memorizes that person's heartbeat shape instead of learning real arrhythmia patterns.

This project builds a **small, honest, CPU-first 1D CNN** that classifies single heartbeats on **completely unseen patients** and **unseen hospital databases**:

- **Fast and tiny:** `9,466`-parameter beat encoder (`ECGCNN1D`) plus an optional `7,684`-parameter strictly causal beat-sequence TCN head (`CausalBeatTCN`, 31-beat receptive field), all CPU-first.
- **Morphology + patient template + rhythm context:** Feeds each 256-sample beat alongside its **strictly causal patient-template residual** `(beat - running_median_template)`, **6 patient-normalized RR features**, and **3 template-residual scalars** (cosine correlation, QRS RMS, P-wave RMS), optionally refined over 31 causal beats by `CausalBeatTCN`.
- **Zero patient leakage:** Train, validation, and test splits share **0 people**, including keeping MIT-BIH records `201` and `202` (same patient) in the same split.
- **Cross-database verified:** Trained on MIT-BIH (`DS1_strict`) plus **SVDB** (78 records, resampled 128 to 360 Hz) and tested blind on **St Petersburg INCART** (32 unseen patients, 75 records, 175,806 beats, resampled 257 to 360 Hz).
- **Interactive dashboard:** A mobile-ready dark Streamlit app (`app.py`) with a live Bayer 4x4 dithered ECG oscilloscope, 1D Grad-CAM beat explorer, and single-beat inference demo.

---

## How it works (30-second overview)

<p align="center">
  <img src="docs/figures/wave3_architecture_dither.png" alt="Wave 3.1 patient-template residual and Wave 3.2 causal 31-beat TCN architecture in Bayer 8x8 dither" width="100%"/>
</p>

### 1. Clean the signal and extract timing (no leakage)
We download the official [MIT-BIH Arrhythmia Database](https://physionet.org/content/mitdb/1.0.0/) (360 Hz), drop the 4 paced recordings (`102, 104, 107, 217`), and always pick the **MLII** lead (even on record `114`, where MLII is channel 1). Each recording is filtered (`0.5 to 40 Hz` zero-phase Butterworth) and sliced into **256-sample windows** (`90` samples before the R-peak, `166` samples after, ~711 ms). Each beat is z-scored on its own, and 6 RR-interval features (`pre_rr`, `post_rr`, `local_mean_rr`, and 3 ratios against each patient's causal 32-beat running median) are concatenated right before the linear head (`64 + 6 -> 4`).

### 2. Map beats into 4 AAMI groups

| Group | What it means | MIT-BIH symbols | Held-out `DS2_strict` beats |
| :---: | :--- | :--- | ---: |
| **`N`** | Normal or bundle-branch beat | `N, L, R, e, j` | 42,180 |
| **`S`** | Supraventricular ectopic (early beat from upper chambers) | `A, a, J, S` | 1,782 |
| **`V`** | Ventricular ectopic (PVC / wide abnormal beat from lower chambers) | `V, E` | 3,201 |
| **`F`** | Fusion (a normal beat and ventricular beat firing together) | `F` | 387 |

> **Why 4 classes instead of 5?** After dropping the 4 paced records per ANSI/AAMI EC57, only `15` unknown/paced (`Q`) beats remain across all 44 records, which is too few to train or evaluate reliably. Every excluded `Q` beat and `2,991` non-beat markers are audited in `data/metadata/dataset_audit.json`.

### 3. Split strictly by patient
Classic splits accidentally put record `201` in train and record `202` in test even though both belong to the **same 68-year-old patient**. Our `strict_inter_patient` split keeps `201` and `202` together in train:

| Partition | Records | Unique people | Total beats | N | S | V | F |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **MIT-BIH Train** | 18 | 17 | 41,128 | 37,312 | 421 | 3,009 | 386 |
| **MIT-BIH Validation** | 5 | 5 | 12,001 | 10,596 | 578 | 798 | 29 |
| **MIT-BIH Held-out Test (`DS2_strict`)** | 21 | 21 | 47,550 | 42,180 | 1,782 | 3,201 | 387 |
| **SVDB (Wave 2 train addition, 128 to 360 Hz)** | 78 | 78 | 184,436 | 162,276 | 12,196 | 9,941 | 23 |
| **INCART (Wave 2 external test, 257 to 360 Hz)** | 75 | 32 | 175,806 | 153,620 | 1,959 | 20,008 | 219 |
| **EDB (Wave 4 blind external test, 250 to 360 Hz)** | 90 | 79 | 790,482 | 784,566 | 1,095 | 4,467 | 354 |

---

## Honest results: v1 -> Wave 1 -> Wave 2 -> Wave 3 -> Wave 4

<p align="center">
  <img src="docs/figures/wave3_progression_dither.png" alt="Empirical progression from v1 baseline to Wave 3.2 on MIT-BIH DS2_strict and external INCART in Bayer 8x8 dither" width="100%"/>
</p>

### Progression across unseen patients

| Version & setup | Test set (unseen patients) | Accuracy | Macro F1 | Balanced Acc | MCC | `S` Se / +P | `V` Se / +P |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Majority baseline (always `N`) | MIT-BIH `DS2_strict` (21 pts) | 88.7% | 0.235 | 0.250 | 0.000 | 0.0% / 0.0% | 0.0% / 0.0% |
| Logistic Regression (balanced) | MIT-BIH `DS2_strict` (21 pts) | 54.9% | 0.330 | 0.411 | 0.148 | 44.3% / 6.7% | 55.6% / 44.6% |
| **v1 CNN** (morphology only, 9,300 params) | MIT-BIH `DS2_strict` (21 pts) | 74.3% | 0.359 | 0.430 | 0.290 | 2.6% / 0.8% | 92.6% / 42.0% |
| **Wave 1 CNN** (+6 RR, 9,336 params) | MIT-BIH `DS2_strict` (21 pts) | 91.9% | 0.494 | 0.486 | 0.591 | 15.5% / 15.6% | 82.1% / 90.4% |
| **Wave 2 CNN** (MIT-BIH + SVDB, 9,336 params) | MIT-BIH `DS2_strict` (21 pts) | 90.2% | 0.481 | 0.524 | 0.580 | 21.2% / 19.3% | 94.8% / 65.1% |
| **Wave 2 CNN** (MIT-BIH + SVDB, 9,336 params) | External INCART (32 unseen pts) | 87.4% | 0.491 | 0.691 | 0.637 | 89.7% / 16.0% | 89.0% / 63.6% |
| **Wave 3.1 CNN** (+causal template channel + 3 scalars, 9,466 params) | MIT-BIH `DS2_strict` (21 pts) | 92.7% | 0.532 | 0.541 | 0.646 | 24.7% / 24.7% | 95.5% / 88.4% |
| **Wave 3.1 Cross-DB** (MIT-BIH + SVDB, 9,466 params) | MIT-BIH `DS2_strict` (21 pts) | 92.2% | 0.539 | 0.563 | 0.643 | 32.7% / 29.4% | 97.3% / 81.6% |
| **Wave 3.1 Cross-DB** (MIT-BIH + SVDB, 9,466 params) | **External INCART (32 unseen pts)** | 92.2% | **0.566** | **0.754** | 0.732 | **90.5%** / **24.6%** | 89.3% / **90.0%** |
| **Wave 3.2 TCN** (MIT-BIH, +7,684 params, RF=31 beats) | MIT-BIH `DS2_strict` (21 pts) | **93.7%** | 0.553 | 0.557 | **0.689** | 30.4% / 36.4% | 94.4% / 86.8% |
| **Wave 3.2 Cross-DB TCN** (raw argmax, 17,150 total params) | MIT-BIH `DS2_strict` (21 pts) | 93.3% | **0.561** | **0.587** | **0.689** | **40.6%** / **41.0%** | **97.7%** / 77.8% |
| **Wave 3.2 Cross-DB TCN** (raw argmax, 17,150 total params) | **External INCART (32 unseen pts)** | 94.1% | 0.565 | 0.708 | 0.785 | 85.9% / 22.0% | 92.0% / 87.8% |
| **Wave 4.1 Mean Ensemble** (CNN 3.1 + TCN 3.2 raw, +0 params) | MIT-BIH `DS2_strict` (21 pts) | **94.4%** | 0.562 | 0.563 | **0.716** | 30.0% / 44.1% | 97.3% / 86.0% |
| **Wave 4.1 Mean Ensemble** (CNN 3.1 + TCN 3.2 raw, +0 params) | **External INCART (32 unseen pts)** | 95.6% | 0.622 | **0.754** | 0.823 | **86.1%** / 40.8% | 90.2% / 92.8% |
| **Wave 4.2 Fusion Synth CNN** (3-seed mean ± SD, 9,466p) | MIT-BIH `DS2_strict` (21 pts) | 91.2 ± 3.1% | **0.591 ± 0.024** | — | 0.629 ± 0.076 | `F` Se: **31.2 ± 2.7%** | (seed 42: 0.613 MF1) |
| **Wave 4.2 Fusion Synth CNN** (3-seed mean ± SD, 9,466p) | **External INCART (32 unseen pts)** | 93.8 ± 3.6% | 0.614 ± 0.042 | — | 0.786 ± 0.087 | `F` Se: **25.9 ± 12.2%** | (seed 42: 0.644 MF1) |
| **Wave 4.3 Causal Streaming CNN** (raw `sosfilt`, 50 ms post-R, no `post_rr`, 9,454p) | MIT-BIH `DS2_strict` (21 pts) | 93.8% | **0.583** | 0.559 | 0.678 | 14.0% / 25.0% | 94.7% / **89.9%** |
| **Wave 4.3 Causal Streaming CNN** (raw `sosfilt`, 50 ms post-R, no `post_rr`, 9,454p) | **External INCART (32 unseen pts)** | **96.4%** | 0.614 | 0.697 | **0.849** | 69.7% / 29.6% | 89.3% / **94.0%** |

### Exploratory external evaluation on European ST-T Database (`EDB`: 90 records, 79 unseen subjects, 790,482 beats)

> **Protocol note (preserving EDB independence):** No model weights, hyperparameters, or thresholds were trained or tuned on EDB. Because EDB has now been inspected across these Wave 3/4 architectures, we label it an **exploratory external evaluation** rather than a permanently untouched final test set, and commit not to perform iterative architecture selection on EDB.

<p align="center">
  <img src="docs/figures/wave4_cross_hospital_dither.png" alt="Wave 4 cross-hospital generalization across MIT-BIH DS2_strict, INCART, and exploratory EDB in Bayer 8x8 dither" width="100%"/>
</p>

| Model (all raw argmax, zero EDB tuning) | Accuracy | Macro F1 (95% patient CI) | MCC (95% patient CI) | `S` Se / +P | `V` Se / +P | `F` Se / +P |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Wave 3.1 Cross-DB CNN** (`9,466` params) | 98.95% | 0.491 `[0.426, 0.539]` | 0.586 `[0.439, 0.710]` | **47.2%** / 22.7% | 96.6% / 50.1% | 0.6% / 0.1% |
| **Wave 3.2 Cross-DB TCN** (`17,150` params) | 98.22% | 0.418 `[0.366, 0.465]` | 0.484 `[0.353, 0.599]` | 40.5% / 6.0% | **97.8%** / 41.0% | 0.0% / 0.0% |
| **Wave 4.1 Mean Ensemble** (0.5/0.5, +0 params) | **99.11%** | 0.487 `[0.427, 0.534]` | **0.618** `[0.463, 0.726]` | 43.7% / 22.5% | 97.1% / 49.0% | 0.3% / 0.4% |
| **Wave 4.2 Fusion Synth CNN** (seed 42, same-rec N/V) | 98.71% | **0.513** `[0.445, 0.566]` | 0.549 `[0.402, 0.667]` | 45.3% / **31.5%** | 97.6% / **50.8%** | **12.1%** / 1.0% |
| **Wave 4.3 Causal Streaming CNN** (raw `sosfilt`, 50 ms, no `post_rr`) | 97.39% | 0.368 `[0.317, 0.426]` | 0.400 `[0.278, 0.529]` | 41.1% / 6.1% | 91.1% / 23.9% | 0.2% / 0.9% |

### Paired patient-level bootstrap difference CIs (1,000 paired subject resamples)

| Comparison (`B - A`) | Dataset (subjects) | `ΔMCC` (95% paired CI, `P(B>A)`) | `ΔMacro F1` (95% paired CI, `P(B>A)`) |
| :--- | :--- | :--- | :--- |
| **Ensemble 4.1 - CNN 3.1** | `DS2_strict` (21) | `+0.008 [-0.017, +0.038]` (`0.74`) | `+0.001 [-0.015, +0.029]` (`0.57`) |
| **Ensemble 4.1 - CNN 3.1** | `INCART` (32) | **`+0.044 [+0.001, +0.082]`** (`0.98`, excludes 0) | `+0.001 [-0.018, +0.020]` (`0.60`) |
| **Ensemble 4.1 - TCN 3.2** | `INCART` (32) | `+0.039 [-0.025, +0.101]` (`0.85`) | **`+0.057 [+0.012, +0.078]`** (`1.00`, excludes 0) |
| **Ensemble 4.1 - TCN 3.2** | `EDB` (79) | **`+0.134 [+0.078, +0.189]`** (`1.00`, excludes 0) | **`+0.069 [+0.046, +0.092]`** (`1.00`, excludes 0) |
| **TCN 3.2 - CNN 3.1** | `EDB` (79) | **`-0.102 [-0.183, -0.020]`** (`0.01`, regresses) | **`-0.073 [-0.106, -0.037]`** (`0.00`, regresses) |
| **Fusion 4.2 - CNN 3.1** | `DS2_strict` (21) | `-0.008 [-0.045, +0.037]` (`0.36`) | `+0.052 [-0.002, +0.099]` (`0.96`) |
| **Fusion 4.2 - CNN 3.1** | `EDB` (79) | `-0.037 [-0.080, +0.015]` (`0.07`) | **`+0.022 [+0.005, +0.039]`** (`1.00`, excludes 0) |

### Empirical findings from Wave 4 & methodological validation
- **Mean Ensemble (4.1) has statistically verified paired gains on external hospitals (+0 params):** On `INCART`, `Ensemble - CNN 3.1` achieves `ΔMCC = +0.044 [+0.001, +0.082]`, and on `EDB`, `Ensemble - TCN 3.2` achieves `ΔMCC = +0.134 [+0.078, +0.189]` (rescuing `TCN 3.2`'s statistically significant EDB regression of `-0.102 [-0.183, -0.020]`). On 21-subject `DS2_strict`, the `+0.008` MCC edge lies within patient sampling variation.
- **Same-record `N`/`V` Fusion synthesis (4.2) validated against real `F` morphology & oversampling control:** Across 3 seeds (`42/43/44`), same-record `N`/`V` blending yields `DS2_strict` Macro F1 `0.591 ± 0.024` and `F` Se `31.2% ± 2.7%`, whereas a matched `+2,000` **simple `F` oversampling + Gaussian/shift jitter control** overfit validation (`val_f1 0.681`) and collapsed to **`0.0%` `F` Se** (`0.556` Macro F1) on unseen `DS2_strict` patients (`Syn - Ctrl ΔMF1 = +0.057 [-0.001, +0.102]`). Morphology audit (`scripts/validate_fusion_morphology.py`) confirms synthetic `F` sits squarely between `N` and `V` (`template_corr` mean `0.713` vs real `F` `0.720`, real `N` `0.923`, real `V` `0.358`; median real-`F` to nearest-synthetic-`F` cosine `0.937`).
- **End-to-end strictly causal Streaming (4.3, `sosfilt` on raw WFDB, 50 ms post-R, zero `post_rr`):** Replacing zero-phase `sosfiltfilt` with strictly one-pass causal `sosfilt` directly on raw WFDB recordings (verified bitwise causal by unit test; using WFDB R-peak timestamps `t_R` as the trigger so live delay equals `QRS_detector_delay + 50 ms + 0.075 ms` single-thread CPU) hits `96.4%` acc / `0.849` MCC on `INCART` and `0.583` Macro F1 / `0.678` MCC on `DS2_strict`, while dropping to `0.400` MCC (`S +P 6.1%`) on ischemic `EDB`.

### Wave 5: Alarm Rates, 5% Review Budget, 5-Min Enrollment, HGB Baseline & Causal QRS

All three operating regimes are reported separately so reference-peak cold-start, labeled patient enrollment, and fully detected-QRS streaming are never conflated:

| Operating Mode / Model | Cohort | Macro F1 | MCC | `S` Se / +P | `S FP/h` | Key Detail / Paired 95% CI |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **Handcrafted HGB Baseline** (27 features, cold-start) | `DS2_strict` (21 pts) | 0.546 | 0.717 | 17.0% / 38.8% | 45.3 | `ΔMCC vs CNN 3.1 = +0.009 [-0.052, +0.098]` |
| **Handcrafted HGB Baseline** (27 features, cold-start) | `INCART` (32 pts) | **0.659** | **0.889** | 80.0% / 42.0% | 57.8 | **`ΔMCC vs CNN 3.1 = +0.110 [+0.031, +0.178]`** |
| **5% Review-Budget Abstention** (`Fusion 4.2` exact @ 5%) | `DS2` / `INCART` / `EDB` | — | **0.770 / 0.891 / 0.804** | `S +P`: **56.3% / 61.5% / 64.7%** | **44.0 / 37.8 / 6.0** | Frozen val-5% thr routes 7.7% / 8.0% / 4.4% |
| **Enrolled Mode (5-min labeled -> `>5 min` eval)** | `DS2_strict` (21 pts) | **0.839** *(cold 0.558)* | **0.909** *(cold 0.698)* | **85.2% / 90.5%** | **15.7** *(cold 57.7)* | **`ΔMCC = +0.211 [+0.056, +0.408]`** (`P=1.00`) |
| **Enrolled Mode (5-min labeled -> `>5 min` eval)** | `INCART` (32 pts) | **0.720** *(cold 0.625)* | **0.924** *(cold 0.778)* | **92.8% / 80.4%** | **12.0** *(cold 58.6)* | **`ΔMCC = +0.146 [+0.084, +0.198]`** (`P=1.00`) |
| **End-to-End Causal QRS + Streaming CNN** (zero ref peaks) | `DS2_strict` (21 pts) | 0.567 | 0.617 | 12.7% / 25.4% | 62.6 *(incl. spurious)* | QRS R/P `96.2%/99.7%`, p95 delay `72.3 ms` |
| **End-to-End Causal QRS + Streaming CNN** (zero ref peaks) | `INCART` (32 pts) | 0.528 | 0.677 | 73.7% / 23.8% | 207.9 *(incl. spurious)* | QRS R/P `84.1%/95.5%`, p95 delay `75.1 ms` |

- **CPU runtime speedup (measured):** Setting `torch.set_num_threads(1)` on CPU eliminates OpenMP barrier thrashing on the 9.5k-param 1D CNN, cutting single-beat inference latency **12.2×** (`0.916 ms -> 0.075 ms/beat`) and speeding up `bs=512` training **1.85×** (`367.9 ms -> 198.5 ms/step`).

### Empirical findings from Wave 3.1 and Wave 3.2

<p align="center">
  <img src="docs/figures/wave3_sfp_audit_dither.png" alt="Causal S false-positive audit comparing Wave 1, Wave 3.1, and Wave 3.2 in Bayer 8x8 dither" width="100%"/>
</p>
- **Patient-template subtraction solved the measured morphology bottleneck (Wave 3.1):** Auditing Wave 1 `S` false positives (`1,494` total) showed `48.6%` came from patient-specific bundle-branch `N` beats (Records 111 `LBBB`, 212 `RBBB`, 231) and `24.0%` from `V` misrouted to `S`. Adding the strictly causal 32-beat median template residual channel (`+130` params) wiped Records 111 and 212 off the top-8 FP list, cut `V -> S` FPs by `72%` (`358 -> 100`), and jumped INCART `V` +P from `63.6% -> 90.0%` and `S` +P from `16.0% -> 24.6%`.
- **Causal 31-beat TCN cut rhythm-context false positives (Wave 3.2):** After Wave 3.1, `78.7%` of remaining `S` FPs (`1,059/1,345`) were AF/flutter/sinus-arrhythmia rhythm context. Adding `CausalBeatTCN` (`7,684` params) cut sinus-arrhythmia FPs on Record 113 by `93.6%` (`249 -> 16`), lifted MIT-BIH `S` +P to `36.4%` (`41.0%` raw Cross-DB), and pushed Cross-DB INCART accuracy to `94.1%` and MCC to `0.785` (raw argmax).
- **Calibration lesson (raw vs 5-patient threshold tuning):** On Wave 3.2 Cross-DB, applying `S/V` multipliers tuned on 5 MIT-BIH validation patients hurt both `DS2_strict` (`S +P: 41.0% -> 34.1%`) and external `INCART` (`S +P: 22.0% -> 13.9%`, `MCC: 0.785 -> 0.717`) compared to raw argmax. Both raw and tuned numbers are saved in `artifacts/metrics/wave3_sequence_evaluation.json`.

### Single-patient sensitivity audit (leave-out Records 232 and 213)
In MIT-BIH `DS2_strict`, two patients dominate minority counts: **Record 232** holds `1,382` of `1,782` `S` beats (mostly sustained atrial rhythm) and **Record 213** holds `362` of `387` `F` beats. Reporting both full and leave-out numbers keeps one recording from hiding real behavior:

| Model | Subset | Accuracy | MCC | `S` Sensitivity (Se) | `S` Positive Predictivity (+P) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Wave 1 (MIT-BIH only) | Exclude 232 & 213 | 95.0% | 0.716 | 42.2% | 9.5% |
| Wave 2 (MIT-BIH + SVDB) | Exclude 232 & 213 | 93.1% | 0.690 | **80.9%** | 16.4% |

- **External INCART 95% patient-level bootstrap CIs (32 patients):** Accuracy `[81.6%, 92.7%]`, Balanced Acc `[58.6%, 73.9%]`, MCC `[0.522, 0.756]`.
- **Why `F` (Fusion) stays near floor:** MIT-BIH validation has only `29` `F` beats, `SVDB` has only `23`, and `362/387` `DS2_strict` `F` beats come from Record `213`. On external INCART (`219` `F` beats across 32 patients), Wave 2 catches `10.5%` of `F` beats (`0.018` F1).

### Confusion matrix & 1D Grad-CAM explanations

<table>
  <tr>
    <td width="46%"><img src="docs/figures/confusion_matrix.png" alt="Held-out confusion matrix"/></td>
    <td width="54%"><img src="docs/figures/correct_examples.png" alt="1D Grad-CAM waveform explanations"/></td>
  </tr>
  <tr>
    <td align="center"><sub>Held-out Wave 1 confusion matrix (counts + recall %)</sub></td>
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
# 1. Download MIT-BIH, audit, filter, extract causal RR + template features, and cache splits
python scripts/prepare_data.py --config configs/default.yaml

# 2. Train Wave 3.1 (9,466-param template-residual 1D CNN) and evaluate on DS2_strict
python scripts/train.py --config configs/default.yaml
python scripts/evaluate.py --config configs/default.yaml --n-bootstrap 1000

# 3. Cross-database (SVDB + INCART), Wave 3.2 Causal TCN, and Wave 4.1 Mean Ensemble
python scripts/prepare_external_dbs.py
python scripts/train_cross_db.py
python scripts/train_wave3_sequence.py
python scripts/evaluate_ensemble.py

# 4. Wave 4.2-4.4: Fusion synthesis + control, end-to-end causal sosfilt streaming, EDB & paired CIs
python scripts/train_wave4_fusion.py
python scripts/validate_fusion_morphology.py
python scripts/train_wave4_streaming.py
python scripts/evaluate_edb.py
python scripts/evaluate_paired_cis.py

# 5. Wave 5: Alarm rates + 5% review budget, 5-min enrolled mode + HGB baseline, end-to-end causal QRS
python scripts/evaluate_wave5_alarms.py
python scripts/evaluate_wave5_enrolled_and_hgb.py
python scripts/evaluate_wave5_causal_qrs.py

# 6. Launch the mobile-ready interactive dashboard
streamlit run app.py
```

Run tests and smoke check:

```bash
pytest -v                       # 45 unit tests (splits, AAMI, causal sosfilt/QRS/RR/template/TCN, fusion, paired bootstrap, alarms, enrollment)
python scripts/smoke_test.py    # End-to-end load -> train -> checkpoint -> predict check
```

---

## Project layout

```text
ecg-heartbeat-classifier/
├── .github/workflows/ci.yml   # GitHub Actions CI running pytest + import checks on every push/PR
├── app.py                     # Mobile-friendly dark Streamlit dashboard + Bayer dither hero
├── configs/default.yaml       # Single source of truth for splits, filter, RR/template features, and training
├── src/ecg_classifier/
│   ├── data/                  # WFDB download, causal sosfilt streaming, RR/template features, fusion synthesis, SVDB/INCART/EDB loaders
│   ├── models/                # 9,466-param ECGCNN1D + 7,684-param CausalBeatTCN + Mean Ensemble
│   ├── training/              # Training loop, sqrt-inverse & focal losses, early stopping, checkpoints
│   ├── evaluation/            # EC57 gross/record-avg Se/+P, leave-out-232/213, patient & paired bootstrap CIs
│   └── inference/             # Single-beat CPU predictor + 1D Grad-CAM attribution
├── scripts/                   # prepare_data, train, evaluate, train_cross_db, train_wave3_sequence, evaluate_ensemble, train_wave4_fusion, validate_fusion_morphology, train_wave4_streaming, evaluate_edb, evaluate_paired_cis, smoke_test
├── tests/                     # 45 automated pytest checks
├── RESEARCH.md                # Full biomedical & ML literature review
└── IMPLEMENTATION_PLAN.md     # Engineering spec and data contracts
```

---

## Known limitations

1. **One-beat lookahead in `post_rr`:** Patient RR normalization is strictly causal (running median of past 32 beats), while `post_rr` reads the interval to the next annotated beat (a 1-beat delay in streaming use).
2. **Pre-annotated R-peaks only:** Inference expects an already-cut 256-sample beat at 360 Hz rather than bundling a standalone QRS detector.
3. **Fusion (`F`) beats remain sparse:** Reliable `F` classification requires larger multi-center fusion cohorts and multi-lead context.

---

## License & references

- **Code:** [MIT License](LICENSE)
- **Datasets:** MIT-BIH Arrhythmia Database ([ODC-By 1.0](https://physionet.org/content/mitdb/1.0.0/)), MIT-BIH Supraventricular Arrhythmia Database ([SVDB](https://physionet.org/content/svdb/1.0.0/)), St Petersburg INCART 12-lead Arrhythmia Database ([INCART](https://physionet.org/content/incartdb/1.0.0/)) via PhysioNet.
- **Key papers:** Moody & Mark (2001, *IEEE EMBM*) · ANSI/AAMI EC57 · de Chazal et al. (2004, *IEEE TBME*) · Luz et al. (2016, *CMPB*) · See [`RESEARCH.md`](RESEARCH.md) for full citations and methodology notes.
