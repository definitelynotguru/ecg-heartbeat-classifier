<p align="center">
  <img src="docs/figures/w6_hero_dither.png" alt="ECG Heartbeat Classifier wave 6 Bayer 8x8 dithered hero banner" width="100%"/>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-6BA68E?style=flat-square" alt="MIT License"/></a>
  <a href="https://github.com/definitelynotguru/ecg-heartbeat-classifier/actions/workflows/ci.yml"><img src="https://github.com/definitelynotguru/ecg-heartbeat-classifier/actions/workflows/ci.yml/badge.svg" alt="CI"/></a>
  <img src="https://img.shields.io/badge/python-3.11%2B-EAE7DF?style=flat-square&labelColor=111417" alt="Python 3.11+"/>
  <img src="https://img.shields.io/badge/c%2B%2B-20%20dependency--free-D49A4A?style=flat-square&labelColor=111417" alt="C++20 dependency-free"/>
  <img src="https://img.shields.io/badge/params-1%2C043%2C506-7B9EC4?style=flat-square&labelColor=111417" alt="1,043,506 parameters"/>
  <img src="https://img.shields.io/badge/tests-66%20passed-6BA68E?style=flat-square&labelColor=111417" alt="66 tests passed"/>
</p>

> **Research disclaimer:** This is a beat-level machine learning research project built on pre-annotated PhysioNet recordings. It is **not** a clinically validated diagnostic system and cannot replace a cardiologist.

---

## 1. What this project does

A 24-hour Holter monitor records roughly **100,000 heartbeats** per person. Many public ECG ML repos randomly shuffle beats from the same patient into both train and test splits, so the model memorizes that person's QRS shape instead of learning real arrhythmia structure. This repository is built around the opposite premise: **every number in this README is measured on patients the model never saw, in hospitals it never trained on, with the exact causal machinery that would run inside a device.**

Three things make it unusual:

- **SphygmosNet** — a purpose-designed `1,043,506`-parameter multi-scale dilated residual 1D CNN (stem `k=13` → stages `(64, 96, 128, 160)` × depth `(2, 3, 3, 2)`, squeeze-excite, dual-pool readout), selected by an empirical architecture screen and protocol ablation grid on a T4 GPU, with every design decision tied to a measured ablation.
- **A dependency-free C++20 streaming engine** (`cpp/`) implementing the *entire* causal chain — WFDB parsing, causal resampling, causal IIR filtering, multi-lead QRS detection, feature extraction, and op-tape neural inference — validated numerically against the Python reference to `5e-07` and running a full 30-minute record in **under one second** (`~2,000×` realtime, `0.282 ms` mean per-beat inference, single thread, zero Python/PyTorch/numpy at runtime).
- **An honest evaluation contract.** Patient-disjoint splits with zero shared subjects, cross-hospital external cohorts, prefix-invariance-tested causal streaming, joint detection+classification event-level metrics (missed detections count as misses, spurious detections as false events), paired patient-level bootstrap CIs, and published negative results.

Evaluated across **three unseen hospital cohorts** (`1,013,838` unseen beats, `132` unseen subjects), with the strict-causal streaming contract treated as a first-class citizen from the first training run — not a deployment afterthought.

---

## 2. Architecture & data protocol

<p align="center">
  <img src="docs/figures/w6_sphygmosnet_dither.png" alt="SphygmosNet architecture and empirical screen in Bayer 8x8 dither" width="100%"/>
</p>

### Signal pipeline and AAMI classes
Recordings are resampled to `360 Hz`, bandpass-filtered (`0.5 to 40 Hz`, zero-phase `sosfiltfilt` offline; one-pass causal `sosfilt` for streaming), and sliced into beat windows. The offline contract uses **256-sample windows** (`90` pre-R, `166` post-R); the strict-causal streaming contract uses **108-sample windows** (`90` pre-R, `18` post-R = `50 ms` — the decision can never see the future). Beats map to four ANSI/AAMI EC57 classes:

| Class | Meaning | PhysioNet symbols | Held-out `DS2_strict` beats |
| :---: | :--- | :--- | ---: |
| **`N`** | Normal or bundle-branch beat | `N, L, R, e, j` | 42,180 |
| **`S`** | Supraventricular ectopic (early upper-chamber beat) | `A, a, J, S` | 1,782 |
| **`V`** | Ventricular ectopic (PVC / wide lower-chamber beat) | `V, E` | 3,201 |
| **`F`** | Fusion (normal and ventricular beats firing together) | `F` | 387 |

> **Why 4 classes instead of 5?** Dropping the 4 paced MIT-BIH records (`102, 104, 107, 217`) per EC57 leaves only `15` unknown/paced (`Q`) beats across all 44 records, too few to train or evaluate reliably. Every excluded beat is logged in `data/metadata/dataset_audit.json`.

### Zero-leakage patient splits
Classic MIT-BIH splits put record `201` in train and `202` in test even though both belong to the same patient. Our `strict_inter_patient` split keeps them together and enforces **0 shared subjects** across all partitions:

| Cohort | Role | Records | Unique subjects | Total beats | N | S | V | F |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **MIT-BIH Train** | Train | 18 | 17 | 41,128 | 37,312 | 421 | 3,009 | 386 |
| **MIT-BIH Validation** | Thresholds & early stop | 5 | 5 | 12,001 | 10,596 | 578 | 798 | 29 |
| **SVDB (`128 -> 360 Hz`)** | Cross-DB train addition | 78 | 78 | 184,436 | 162,276 | 12,196 | 9,941 | 23 |
| **MIT-BIH `DS2_strict`** | Held-out test | 21 | 21 | 47,550 | 42,180 | 1,782 | 3,201 | 387 |
| **INCART (`257 -> 360 Hz`)** | External test | 75 | 32 | 175,806 | 153,620 | 1,959 | 20,008 | 219 |
| **EDB (`250 -> 360 Hz`)** | Exploratory external test* | 90 | 79 | 790,482 | 784,566 | 1,095 | 4,467 | 354 |

*\*Protocol disclosure: no weights, hyperparameters, or thresholds were trained or tuned on EDB. Because EDB was inspected across earlier model waves, we label it an **exploratory external cohort** rather than a permanently untouched final test set.*

---

## 3. The empirical campaign — every design choice has a receipt

SphygmosNet was not designed in one shot. It came out of a deterministic experiment grid (`scripts/run_sphygmos_grid.py`, run on a Tesla T4) with four phases: an architecture screen, a protocol ablation, final 3-seed runs with full cross-cohort evaluation, and a parallel strict-causal streaming campaign. The grid treats negative results as first-class output.

### Phase 1 — architecture screen (validation macro F1, 40 epochs)

| Variant | Params | Val macro F1 (tuned) | Verdict |
| :--- | ---: | ---: | :--- |
| **canonical** (widths `64/96/128/160`, depths `2/3/3/2`) | 1,043,506 | **0.7508** | **winner** |
| widek5 (wider stem kernels) | 1,153,444 | 0.7371 | worse despite more params |
| deepnarrow (deeper, narrower) | 818,427 | 0.7095 | worst — depth without width starves capacity |
| control_cnn (the wave-5 `9.5k` architecture) | 9,466 | 0.6551 | quantifies the capacity gap |

### Phase 2 — protocol ablation on the winning architecture

| Ablation | Val macro F1 (tuned) | Δ val | INCART MCC / MF1 (cross-hospital) |
| :--- | ---: | ---: | ---: |
| **base** (light aug, fusion synthesis, sqrt-inverse loss, ls `0.05`) | **0.7508** | — | `0.788 / 0.559` |
| fusion synthesis OFF | 0.6467 | **-0.1041** | `0.872 / 0.626` |
| strong augmentation | 0.7620 | +0.0112 | `0.837 / 0.591` |
| focal loss variant | 0.7592 | +0.0084 | `0.772 / 0.556` |
| label smoothing off (ls `0.05 → 0`) | 0.7484 | -0.0023 | `0.793 / 0.585` |
| augmentation off | 0.6747 | -0.0761 | `0.828 / 0.584` |

**Read the rightmost column carefully — it is the most important measurement in this repository.** Every ablation that *loses* validation macro F1 (fusion off, ls off, aug off) actually *wins* cross-hospital on INCART. Validation rewards fitting the training hospital's morphology distribution; cross-hospital generalization punishes it. The final configuration (`strong augmentation`) is the one ablation that improves both, which is why it survived — but the inversion above is exactly why this repo refuses to trust small validation margins anywhere else.

### Phase 3/4 — final benchmark (3 seeds, mean ± std; strict patient-disjoint evaluation)

| Model | Params | `DS2_strict` MCC / MF1 | `INCART` MCC / MF1 | Exploratory `EDB` MCC / MF1 |
| :--- | ---: | ---: | ---: | ---: |
| **SphygmosNet (offline contract)** | 1,043,506 | **0.720±0.008 / 0.613±0.010** | **0.833±0.041 / 0.608±0.027** | **0.457±0.051 / 0.441±0.029** |
| SphygmosNet (streaming contract, strict-causal 108/7) | 1,043,506 | **0.709±0.015 / 0.611±0.076** | **0.868±0.035 / 0.662±0.036** | **0.431±0.026 / 0.391±0.008** |
| CNN 3.1 (wave-5 baseline) | 9,466 | `0.708 / 0.561` | `0.779 / 0.621` | `0.586 / 0.491` |
| Mean Ensemble 4.1 | 17,150 | `0.716 / 0.562` | `0.823 / 0.622` | `0.618 / 0.487` |
| Handcrafted HGB baseline | trees | `0.717 / 0.546` | `0.889 / 0.659` | — |

**Paired patient bootstrap — does capacity actually generalize?** (SphygmosNet-1M seed-mean minus the `9.5k` control, both raw argmax, identical patient resamples, `1,000` replicates):

| Cohort | Δ macro F1 (95% CI) | Δ MCC (95% CI) | P(SphygmosNet better) |
| :--- | :--- | :--- | ---: |
| `DS2_strict` (21 patients) | **+0.104 `[+0.025, +0.150]`** | **+0.142 `[+0.038, +0.236]`** | 0.998 / 1.000 |
| `INCART` (32 patients, unseen hospital) | **+0.030 `[+0.001, +0.058]`** | **+0.084 `[+0.052, +0.114]`** | 0.976 / 1.000 |

Every interval excludes zero. Capacity was genuinely the binding constraint of the wave-5 architecture — measured, not assumed. Full detail in `artifacts/metrics/wave6_paired_bootstrap.json`.

---

## 4. The dependency-free engine — research you can actually deploy

<p align="center">
  <img src="docs/figures/w6_engine_dither.png" alt="The dependency-free C++ streaming engine in Bayer 8x8 dither" width="100%"/>
</p>

Most research ECG classifiers never leave Python. This one ships a complete **C++20 reimplementation of the entire causal chain** (`cpp/`, no external libraries beyond the standard library and optional Apple Accelerate): WFDB format `212/16` parsing, causal linear resampling, causal Butterworth filtering with exact `scipy` initial conditions, multi-lead QRS detection, beat windowing and z-scoring, running template residuals, RR context — and the neural network itself, executed as a flat **op-tape** (BN folded into convolutions at export, `im2col`+`sgemm` convs, fused GELU).

Every number is measured:

| Claim | Evidence |
| :--- | :--- |
| Numerically exact vs the Python reference | end-to-end per-beat probabilities match to **`1.1e-06`** max abs diff on a 30-minute record; inference-only diff `3e-08` |
| Exact detection parity | `2,592/2,592` identical R-peaks on record `200` (C++ vs Python), identical causal lead scores |
| `2,090×` realtime | full 30-minute MIT-BIH record processed in `861 ms` wall time, single thread, Apple M4 |
| `0.282 ms` mean per-beat inference | SphygmosNet-1M, vs `0.855 ms` for the 9.5k-param PyTorch CPU baseline — the bigger model is faster because the engine is better |
| `79 ms` end-to-end p95 decision latency | raw sample → causal detection decision → classification, worst-case 257 Hz input including the resampling buffer |

---

## 5. The axis problem — causal multi-lead QRS detection

<p align="center">
  <img src="docs/figures/w6_detection_dither.png" alt="The axis problem and causal multi-lead detection reformation in Bayer 8x8 dither" width="100%"/>
</p>

A detection failure analysis across all 75 INCART records exposed the real bottleneck in end-to-end streaming: **lead II is axis-dependent**, and on exactly the patients who need detection most it sees almost nothing (record `I57`: `34%` recall on lead II vs `100%` on V5). The fix is strictly causal and costs zero dead time:

- **Warmup-window lead scoring (`regpeaks`):** during the first `3 s` (the same window the detector already needs for threshold estimation), each lead is scored by the count and interval-regularity of above-`p90` MWI peaks. Noise is peaky but aperiodic, so the scorer empirically rejects noisy leads — validated exact between the Python and C++ implementations.
- **Search-back:** if no detection occurs within `1.66×` the running median RR, the effective threshold halves — recovers amplitude-modulated beats (record `228`: recall `29% → 81%`).

Measured on full databases (all records, not a convenient subset):

| Database | v1 (fixed lead II) | v2 (causal multi-lead + search-back) |
| :--- | :--- | :--- |
| INCART (75 rec) | `93.2 / 98.5` R/P | **`98.6 / 98.8`** R/P |
| MIT-BIH excl. paced (EC57 basis) | `93.1 / 96.5` | **`95.4 / 99.6`** |
| EDB (2-hour records, exploratory) | — | **`99.7 / 99.8`** |

A union-of-two-leads variant recovers even more recall on the hardest records (`201`: `74% → 93%`; `I14`: `69% → 99.8%`) at a precision cost concentrated in noise-spike records — the end-to-end tradeoff is arbitrated by joint evaluation below, not by detector-side rules (a noise-guard variant was tested and **rejected**: it destroyed recall before helping precision, because artifact false positives are *large*-amplitude; discriminating them is the classifier's job).

### Joint detection + classification evaluation (the honest end-to-end number)

Conditional-on-detection classification metrics flatter the system. The joint evaluation counts missed reference beats as misses and unmatched detections as false events, per class, end-to-end:

| Cohort | Detection R/P | Joint event-level macro F1 | Matched-only macro F1 | End-to-end p95 | Detection mode |
| :--- | :--- | ---: | ---: | ---: | :--- |
| MIT-BIH `DS2` | `99.5 / 95.9` | **0.598** | 0.638 | `78 ms` | union (arbitrated) |
| INCART | `99.7 / 98.9` | **0.652** | 0.677 | `76 ms` | union (arbitrated) |
| EDB (exploratory) | `98.6 / 99.4` | **0.372** | 0.395 | `77 ms` | single (arbitrated) |

*Detection-mode arbitration is empirical, per cohort — MIT-BIH `DS2`: union−single Δ=`+0.043`; INCART: union−single Δ=`+0.017`; EDB (exploratory): union−single Δ=`-0.042`. Missed reference beats count as misses and unmatched detections as false events in the joint columns.*

Episode-based alarm burden (an episode is a run of ≥3 consecutive ectopic beats — the unit a clinician actually responds to):

| Cohort | `S` episode sensitivity | `S` false alarms/h | `V` episode sensitivity | `V` false alarms/h |
| :--- | ---: | ---: | ---: | ---: |
| MIT-BIH `DS2` | 14.1% | 1.0 | 91.5% | 40.1 |
| INCART | 18.8% | 2.1 | 60.1% | 11.9 |
| EDB (exploratory) | 0.0% | 0.9 | 83.0% | 4.8 |

---

## 6. Beyond cold-start: enrollment, review budget & adaptation honesty

| Operating Mode | Cohort | Macro F1 | MCC | `S` Se / +P | `S FP/h` | Paired 95% CI |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **5-Min Labeled Enrollment** (eval `>5 min`) | `DS2_strict` (21 pts) | **0.839** *(cold 0.558)* | **0.909** *(cold 0.698)* | **85.2% / 90.5%** | **15.7** *(cold 57.7)* | **`ΔMCC = +0.211 [+0.056, +0.408]`** |
| **5-Min Labeled Enrollment** (eval `>5 min`) | `INCART` (32 pts) | **0.720** *(cold 0.625)* | **0.924** *(cold 0.778)* | **92.8% / 80.4%** | **12.0** *(cold 58.6)* | **`ΔMCC = +0.146 [+0.084, +0.198]`** |
| **5% Review Budget** (`Fusion 4.2` exact @ 5%) | `DS2` / `INCART` / `EDB` | — | **0.770 / 0.891 / 0.804** | `S +P`: **56.3% / 61.5% / 64.7%** | **44.0 / 37.8 / 6.0** | frozen val-5% threshold |

### Negative result: unsupervised adaptation does not replace labels

We tested whether causal, deployment-feasible unsupervised adaptation — class-prior tracking and per-class morphology prototypes, both feedback-bounded, prefix-invariance unit-tested — could recover part of the enrollment gain **without** the 5 minutes of labels. Configurations were tuned on the validation cohort only, frozen, then evaluated once:

| Cohort | Baseline pooled MF1 | Adapted pooled MF1 | Paired per-patient ΔMF1 (95% CI) | Verdict |
| :--- | ---: | ---: | :--- | :--- |
| `DS2_strict` | 0.561 | 0.565 | **`-0.011 [-0.029, +0.006]`** | no significant gain |
| `INCART` | 0.621 | 0.652 | **`-0.006 [-0.016, +0.005]`** | pooled gain concentrated in long stable records; no per-patient gain |

The mechanism-level autopsy is the interesting part: on a typical record, **zero** minority-class beats ever pass the confidence gate required for safe adaptation (479/480 confident beats are class `N`) — confident unsupervised evidence exists only for the dominant class, exactly inverse to need. Prototype correction therefore never fires, and prior correction can only amplify whatever the cold model already believes. **Conclusion:** the binding constraint in personalization is label information, not patient statistics — the 5-minute labeled enrollment remains the honest recommendation. The harness (`scripts/evaluate_unsupervised_adaptation.py`) is model-agnostic and ships for replication.

---

## 7. Wave 7 — stress tests, new cohorts, and the improvement loop

Wave 7 expands the evaluation surface beyond clean-cohort classification: real-noise stress tests,
a corruption battery, end-to-end engine noise injection, a fourth external database (SDDB, sudden-death
24h recordings), and a second GPU training round driven by what scored worst.

### Noise stress (NSTDB noise injected into unseen-patient beats, DS2 strict)

Real baseline-wander / electrode-motion / muscle-artifact noise segments scaled to target SNR.

| noise | model | clean | 24 dB | 12 dB | 0 dB | −6 dB |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| baseline wander | SphygmosNet-1M (round-1, clean-trained) | 0.679 | 0.685 | 0.707 | 0.656 | 0.560 |
| baseline wander | **SphygmosNet noise-trained (deployed winner)** | **0.713** | 0.716 | 0.708 | **0.741** | **0.691** |
| baseline wander | control CNN 9.5k | 0.493 | 0.493 | 0.488 | 0.384 | 0.188 |
| electrode motion | SphygmosNet-1M (round-1) | 0.679 | 0.682 | 0.704 | 0.662 | 0.605 |
| electrode motion | **SphygmosNet noise-trained (deployed winner)** | **0.713** | 0.710 | 0.720 | **0.722** | **0.698** |
| electrode motion | control CNN 9.5k | 0.493 | 0.492 | 0.491 | 0.391 | 0.244 |

SphygmosNet degrades gracefully to 0 dB everywhere; at −6 dB (noise 4x signal power) the clean-trained
model holds 0.56-0.62 where the control collapses to 0.19-0.24. The noise-trained deployment winner is
nearly flat across the entire SNR range: 0.69-0.72 even at −6 dB. (Absolute values use a class-rebalanced
subsample for pairwise consistency; deltas within each arm are the meaningful quantity.)

### Corruption battery (DS2 strict, deviation from clean macro F1)

Seven corruption families at graded severities. SphygmosNet is powerline-immune (flat 0.635-0.642
across all 50/60 Hz severities while the control collapses 0.53 to 0.24), quantization-invariant down
to 4-bit, jitter-invariant, graceful under clipping/time-warp; polarity inversion is the only mild cost
(-0.018). Amplitude/DC corruptions are invariant-by-construction under per-beat z-scoring (excluded by design).

### End-to-end engine stress (noise injected into the RAW signal, full C++ chain)

Detection recall stays 0.996 for baseline-wander and muscle artifact at all SNRs through the real
deployed chain. Electrode motion is the one real threat: detection precision drops to 0.77-0.83 at
extreme SNR (spurious detections). Documented as a known limit.

### SDDB — the hardest cohort, and the label-quality trap

SDDB ships with audited (.atr) and unaudited machine (.ari) annotations. The .ari files flatline ectopy
(record 32: 13.4% paced beats in .atr vs ~0% in .ari) — evaluating against them punishes the model for
detecting the beats the labels miss. All SDDB numbers here use the 12 audited records only (771k beats).

| configuration | macro F1 | MCC | accuracy | V F1 |
| :--- | ---: | ---: | ---: | ---: |
| offline ens3 cold-start | 0.429 | 0.484 | 0.920 | 0.706 |
| streaming ens3 cold-start | 0.398 | 0.513 | 0.943 | 0.572 |
| offline + 5-min enrollment | 0.464* | 0.719 | 0.972 | 0.795 |

*enrollment MF1 is computed on present-class basis over fewer patients; MCC is the paired comparison.
5-minute labeled enrollment rescue: MCC 0.506 -> 0.719 (+0.213) on identical post-enrollment beats.

### Streaming vs offline contract (3-seed ensembles, raw argmax)

| cohort | offline ens3 MF1 | streaming ens3 MF1 | delta |
| :--- | ---: | ---: | ---: |
| DS2 strict | 0.656 | 0.703 | +0.048 |
| INCART | 0.623 | 0.648 | +0.025 |
| EDB | 0.499 | 0.449 | -0.050 |
| SDDB | 0.429 | 0.398 | -0.032 (MCC +0.029 to streaming) |

The strict-causal contract wins the two primary cross-hospital evaluations. Its cost is concentrated
in V sensitivity on extreme-morphology cohorts.

### Deployment artifact corrections

- The engine originally shipped validation-tuned class multipliers baked into the exported weights.
  Wave-6's own cross-hospital evidence says tuning does not transfer; wave-7 system-level measurement
  confirms raw argmax beats tuned end-to-end (rec 200: MF1 0.529 vs 0.478). The shipped weights are
  now raw, and `--weights` accepts comma-separated prefixes for probability-averaged seed-ensemble
  inference (validated to 6.7e-07; 0.74 ms/beat for 3 members).
- Streaming features depend on full per-record beat history: any evaluation that subsamples beats
  before building them fabricates RR gaps (scored 0.32 where truth is 0.73 — caught by control
  experiment). The evaluator builds full, then subsamples.

### Round-2 improvement grid (Tesla T4)

### Round-2 improvement grid — noise augmentation is the biggest lever found in either round (Tesla T4, 9 runs)

Headline scores (raw argmax, macro F1 / MCC):

| arm | DS2 | INCART | EDB |
| :--- | ---: | ---: | ---: |
| widek5 replication, mean of 3 seeds | **0.678** | 0.597 | 0.510 |
| inversion-combo + noise-aug | **0.700** / 0.769 | 0.624 / 0.849 | 0.481 |
| canonical + noise-aug | 0.658 / 0.736 | 0.622 / 0.856 | **0.516** |
| widek5 streaming | 0.632 | **0.641** | 0.428 |
| deepnarrow streaming + noise-aug | 0.692 / 0.748 | 0.627 / 0.845 | 0.454 |

Verified causal contribution of noise augmentation (paired patient bootstrap, same seed/architecture,
only training noise differs): **DS2 patient-mean +0.033 MF1 [+0.010, +0.060], P=1.000 — definitive**;
INCART +0.003 [-0.015, +0.022] — neutral on clean signals. Noise augmentation's cross-hospital value
is robustness under noise, not clean discrimination. Under real NSTDB noise the same comparison is not
close: +0.13 MF1 at -6 dB baseline wander, and the noise-trained curve is nearly flat across the entire
SNR range where the clean-trained model degrades.

Honest caveats, measured not speculated:

- The round-1 "inversion" story (validation losers generalize better) is dead: inversion-clean is
  mediocre (DS2 0.574). What looked like fusion/label-smoothing effects was noise; the real effect was
  noise robustness all along.
- inversion+nz's DS2 MF1 edge comes entirely from an F-class anomaly (F1 0.338, 4x anything ever
  measured, one seed, three-way confound). On clinically real classes canonical+noise-aug matches or
  beats it. Replication seeds are the arbiter (round-3).
- Per-patient heterogeneity: noise augmentation improves the median DS2 patient (0.715 -> 0.741) and
  lifts the worst-case floor (0.366 -> 0.467), but on INCART it is a per-patient coin flip — pooled
  gains hide heterogeneity.
- Noise augmentation does not rescue SDDB cold-start (streaming-nz MF1 0.404 vs 0.398): the
  sudden-death gap is morphology shift, not noise sensitivity. Only labeled enrollment closes it.
  Different failure modes need different interventions.

### Calibration and abstention — confidence quality is a separate axis

| arm | DS2 ECE | INCART ECE |
| :--- | ---: | ---: |
| canonical (label-smoothed) | 0.139-0.148 | 0.143-0.149 |
| inversion+nz (no smoothing) | **0.017** | **0.005** |

Label-smoothed models are systematically underconfident (fixable to ECE 0.02-0.03 with validation-fit
temperature T≈0.47, and the fix transfers to unseen hospitals). The inversion arm is calibrated out of
the box. Abstention cashes it out: ranking beats by confidence and acting only on the most-confident
half yields **99.3% accuracy on DS2 and 99.9% on INCART** — the review-budget workflow the dashboard
simulates is not cosmetic.

### Test-time augmentation — a clean negative

TTA-5 (mean probs over ±4/±8-sample shifts) changes MF1 by -0.0004/-0.0009 on DS2/INCART.
Shift-invariance is already baked in by training augmentation; the deployment engine correctly stays
single-shot.

### Round-3 grid — winner selection by pre-registered rule (14 runs, 68.1 GPU-minutes, zero failures)

The selection rule was registered before results: a streaming ensemble must beat the incumbent
(round-1 streaming ens3, DS2 0.703 / INCART 0.648) with bootstrap P>0.9 on at least one primary
cohort and no regression on the other.

| family (seed ensemble) | DS2 MF1 | INCART MF1 | EDB MF1 |
| :--- | ---: | ---: | ---: |
| **deepnarrow streaming+nz ens3 — WINNER** | **0.7118** | 0.6668 | 0.4688 |
| inversion streaming+nz ens3 | 0.6981 | 0.6428 | 0.4008 |
| widek5 streaming+nz ens3 | 0.6598 | **0.6679** | 0.4580 |
| canonical offline+nz ens2 | 0.6728 | 0.6374 | 0.4981 |
| inversion offline+nz ens2 | 0.5762 | 0.6357 | 0.4941 |
| round-1 streaming ens3 (incumbent) | 0.7030 | 0.6480 | 0.4490 |

Winner bootstrap vs incumbent (paired patients): INCART +0.014 MF1 [+0.005, +0.024] P=1.000;
DS2 -0.001 [-0.023, +0.020] — neutral, no regression evidence. The winner ships as the deployment
artifact: exported to the C++ engine, validated end-to-end on the trained weights (2592/2592 exact
R-peaks, max probability deviation 1.4e-06, 0.22 ms/beat), and committed to `assets/exported/`.

Replication verdicts:

- The inversion+nz offline replication **fails** (seeds 43/44: DS2 0.58/0.63 vs s42's 0.700 — seed
  luck), and inversion streaming ensembles regress patient-level (INCART bootstrap P=0.040).
  Inversion is dead as a deployment direction.
- The F-class breakthrough replicates but reattributes: noise-augmented streaming seeds detect fusion
  consistently (F1 0.34 x3, ensemble 0.395) — but round-1 streaming already hit 0.375. The mechanism
  is the streaming contract's causal template-residual channel, which exposes exactly what fusion
  beats are: deviations from the patient's own morphology template. Noise augmentation's real
  F-effect is seed-consistency (round-1 seeds swung 0.17-0.37).
- Enrollment rescue generalizes: INCART cold-start MF1 0.625/MCC 0.842 becomes enrolled 0.726/0.926,
  and 5 minutes of labeled beats essentially fixes the S-class problem there (S F1 0.53 -> 0.84).

## 8. Engineering speedups, methodology & honest limits

- **12.2× CPU inference speedup:** on a `9.5k`-parameter 1D CNN, default multi-thread OpenMP barrier synchronization costs far more than the convolution math. `torch.set_num_threads(1)` cut single-beat latency `0.916 ms → 0.075 ms`. The C++ engine then made the *million-parameter* model faster than that (`0.282 ms`) — the lesson generalizes: small-model latency is dominated by runtime overhead, not arithmetic.
- **Fusion synthesis vs. oversampling control:** a matched `+2,000` simple `F` oversampling control overfit validation and collapsed to `0.0%` `F` sensitivity on unseen patients, while same-record `N/V` blending holds `31.2% ± 2.7%` `F` Se across 3 seeds — and at 1M-param scale the fusion ablation is worth `0.104` validation macro F1.
- **Single-patient concentration in `DS2_strict`:** record `232` holds `1,382 / 1,782` `S` beats and record `213` holds `362 / 387` `F` beats; per-patient paired bootstraps, not pooled metrics, are the arbiter everywhere in this repo.
- **Apparent `S FP/h` exposure:** false-alarm-per-hour metrics use annotated beat span per record and represent apparent research alarm rates, not clinically validated continuous Holter alarm rates.
- **EDB is exploratory** (see protocol disclosure in §2) — no final claim rests on it.

---

## 9. Quickstart (runs on any CPU)

```bash
git clone https://github.com/definitelynotguru/ecg-heartbeat-classifier.git
cd ecg-heartbeat-classifier
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

```bash
# 1. Data: download + audit MIT-BIH / SVDB / INCART / EDB, extract causal features, cache splits
python scripts/prepare_data.py --config configs/default.yaml
python scripts/prepare_external_dbs.py

# 2. Train + evaluate the reference CNN baseline
python scripts/train.py --config configs/default.yaml
python scripts/evaluate.py --config configs/default.yaml --n-bootstrap 1000

# 3. SphygmosNet empirical campaign (GPU recommended; the grid is deterministic and resumable)
python scripts/run_sphygmos_grid.py

# 4. Dependency-free C++ engine: build, validate numerics, benchmark, run joint evaluation
make -C cpp
python scripts/wave6_finalize.py --artifacts sphygmos_results
python scripts/evaluate_joint_system.py --weights assets/exported/sphygmos_stream --out artifacts/joint.json

# 5. Launch the interactive dashboard
streamlit run app.py
```

Verify everything locally:

```bash
pytest -v                       # 66 unit tests (splits, AAMI, prefix-causal QRS/sosfilt, adaptation causality, op-tape parity)
python scripts/smoke_test.py    # end-to-end load -> train -> checkpoint -> predict check
```

---

## 10. Project layout

```text
ecg-heartbeat-classifier/
├── app.py                     # Dark Swiss-editorial Streamlit dashboard — dithered canvas, live C++ streaming engine
├── cpp/                       # Dependency-free C++20 engine: WFDB, causal DSP, multi-lead QRS, op-tape inference
├── configs/default.yaml       # Reproducible hyperparameters, split mode, and paths
├── docs/figures/              # Bayer 8x8 Swiss-editorial plates (scripts/render_wave6_visuals.py)
├── src/ecg_classifier/
│   ├── data/                  # WFDB I/O, AAMI mapping, splits, causal sosfilt/QRS/RR/template, fusion synthesis
│   ├── models/                # SphygmosNet (1,043,506p), ECGCNN1D (9,466p), CausalBeatTCN, HGB baseline
│   ├── training/              # Training loops, focal/sqrt-inverse losses, fusion synthesis, L2-SP enrollment
│   ├── evaluation/            # EC57 metrics, alarm-first S FP/h, episode metrics, paired bootstrap CIs
│   └── inference/             # CPU predictor, 1D Grad-CAM, causal unsupervised adaptation harness, demo engine
├── scripts/                   # Deterministic experiment grid, export, joint evaluation, rendering, audits
├── tests/                     # 66 automated pytest checks
├── RESEARCH.md                # Full biomedical & ML literature review
└── IMPLEMENTATION_PLAN.md     # Engineering spec and data contracts
```

## License

Released under the [MIT License](LICENSE). PhysioNet datasets (`MIT-BIH`, `SVDB`, `INCART`, `EDB`) remain subject to their original PhysioNet Open Data Commons Attribution licenses.
