# ECG Heartbeat Classifier (MIT-BIH Inter-Patient 1D CNN)

A lightweight, CPU-first one-dimensional Convolutional Neural Network (1D CNN) for beat-level ECG morphology classification on the MIT-BIH Arrhythmia Database, evaluated under a strictly subject-disjoint inter-patient protocol.

> **Experimental Research Disclaimer.** This project is a beat-level machine learning research prototype trained on pre-annotated MIT-BIH R-peaks. It is not a clinically validated medical device and cannot diagnose patients, predict cardiac events, or replace clinical ECG interpretation.

## 1. Project overview

Automated heartbeat classification is sensitive to data leakage and class imbalance. Many public benchmarks split individual beats randomly across train and test sets, allowing models to memorize patient-specific QRS shapes rather than arrhythmia morphology. This repository implements a reproducible, strictly subject-disjoint pipeline that:

1. Downloads and audits all 48 MIT-BIH Arrhythmia Database recordings via `wfdb`.
2. Excludes the four ANSI/AAMI EC57 paced recordings (`102, 104, 107, 217`) and maps annotations to the four primary AAMI superclasses (`N, S, V, F`), logging excluded `Q` and non-beat annotations explicitly.
3. Enforces zero subject overlap across train, validation, and held-out test partitions, explicitly resolving the known subject overlap between records `201` and `202`.
4. Trains a 9,300-parameter 1D CNN on CPU using training-only class weights, early stopping on validation macro F1, and controlled validation-only ablations.
5. Evaluates the selected checkpoint once on the 21 unseen held-out test subjects (`DS2_strict`) with 1,000-resample patient-level bootstrap 95% confidence intervals, reference baselines, and 1D Grad-CAM waveform attribution.
6. Serves a local dark scientific Streamlit dashboard (`app.py`) with a Bayer 4x4 ordered-dither ECG oscilloscope header inspired by `dithercn.dev`.

## 2. Problem statement

Given a fixed-length single-lead ECG segment `x in R^256` centered on an annotated R-peak at 360 Hz, predict its AAMI heartbeat class `y in {N, S, V, F}` on recordings from previously unseen subjects.

## 3. Dataset information

- **Source:** [MIT-BIH Arrhythmia Database (PhysioNet, v1.0.0)](https://physionet.org/content/mitdb/1.0.0/) (Moody and Mark, 2001).
- **Recordings:** 48 two-channel ambulatory recordings (~30 minutes each, 650,000 samples/channel) from 47 unique subjects, sampled at 360 Hz.
- **Excluded paced records (4):** `102, 104, 107, 217` (configurable in `configs/default.yaml`).
- **Lead selection:** Priority lookup `["MLII", "V5", "V2", "V1", "V4"]`. All 44 non-paced records provide `MLII` (channel 0 in 43 records, channel 1 in record `114`, where channel 0 is `V5`).
- **Audit totals (44 loaded records, 0 failed):**
  - Extracted 4-class beats: `100,679`
  - Excluded AAMI `Q` annotations: `15`
  - Excluded non-beat annotations (`+`, `~`, `|`, etc.): `2,991`
  - Dropped incomplete boundary beats: `39`

## 4. Why ECG heartbeat classification matters

Manual beat-by-beat inspection of 24-hour Holter recordings (~100,000 beats per patient) is slow and fatigue-prone. Reliable automated pre-screening on resource-constrained hardware (CPUs, wearables, bedside monitors) helps surface ectopic ventricular and supraventricular activity for clinical review, provided evaluation reflects real inter-patient generalization rather than intra-patient memorization.

## 5. Model architecture

`ECGCNN1D` (`src/ecg_classifier/models/cnn1d.py`) operates directly on raw numerical 1D ECG waveforms of shape `(B, 1, 256)` and outputs 4 raw logits compatible with `nn.CrossEntropyLoss` (no softmax inside `forward()`).

```
Input (B, 1, 256)
  -> Conv1d(1 -> 16, k=7, pad=3, bias=False) -> BatchNorm1d(16) -> ReLU -> MaxPool1d(2)   # (B, 16, 128)
  -> Conv1d(16 -> 32, k=5, pad=2, bias=False) -> BatchNorm1d(32) -> ReLU -> MaxPool1d(2) # (B, 32, 64)
  -> Conv1d(32 -> 64, k=3, pad=1, bias=False) -> BatchNorm1d(64) -> ReLU                 # (B, 64, 64)
  -> AdaptiveAvgPool1d(1) -> Flatten -> Dropout(0.3) -> Linear(64 -> 4)                  # (B, 4) logits
```

- **Trainable parameters:** `9,300` (~37 KB in float32).
- **Measured CPU single-beat latency:** `0.99 ms` median (`1.90 ms` p95, measured over 200 runs on CPU).

### How 1D convolution learns ECG morphology

For an input waveform `x[t]` and a learned kernel `w` of length `K`, a 1D convolutional filter computes:

`(w * x)[t] = sum_{k=0}^{K-1} w[k] * x[t + k - floor(K/2)]`

Each filter acts as a learnable matched filter sliding across time. In block 1 (`k = 7`, ~19 ms at 360 Hz), filters respond to sharp local slopes (QRS upstroke/downstroke, R-peak curvature). After max pooling, blocks 2 and 3 span wider effective receptive fields (~150 to 250 ms), combining local slopes into composite patterns such as widened ventricular QRS complexes or discordant ST-T segments.

## 6. Preprocessing workflow

1. **Sampling rate verification:** Native `360 Hz` is enforced on every record (no resampling).
2. **Zero-phase bandpass filtering:** 4th-order Butterworth bandpass (`0.5 Hz` to `40.0 Hz`, `scipy.signal.butter(..., output="sos")` + `sosfiltfilt`) removes baseline wander (< 0.5 Hz) and 50/60 Hz powerline/EMG noise without phase shift.
3. **R-peak-centered segmentation:** Fixed 256-sample window (`90` samples / `250.0 ms` pre-R for the P-wave and PR segment; `166` samples / `461.1 ms` post-R for QRS, ST, and T-wave). Boundary segments extending outside `[0, N)` are dropped (`39` beats across 44 records; `edge` padding is also supported and unit-tested).
4. **Leak-free normalization:** Per-window z-score `x_norm = (x - mean(x)) / std(x)` computed in float64 per beat (with constant-segment zero guard), ensuring zero statistical leakage across splits.
5. **Disk caching:** Processed `.npz` partitions and `data/metadata/cache_manifest.json` (keyed by a SHA-256 hash of preprocessing and split settings) prevent redundant reprocessing.

## 7. Annotation mapping

| AAMI Class | MIT-BIH Symbols | Description | Modeled |
| --- | --- | --- | --- |
| `N` (0) | `N, L, R, e, j` | Non-ectopic (normal, bundle branch block, escape) | Yes |
| `S` (1) | `A, a, J, S` | Supraventricular ectopic | Yes |
| `V` (2) | `V, E` | Ventricular ectopic (PVC, ventricular escape) | Yes |
| `F` (3) | `F` | Fusion of ventricular and normal beat | Yes |
| `Q` | `/, f, Q` | Paced / unknown (only 15 beats left after excluding paced records) | Audited, excluded |

## 8. Patient-level splitting methodology

The traditional de Chazal et al. (2004) 22/22 split places record `201` in DS1 and record `202` in DS2, even though both recordings come from the same 68-year-old male subject.

For the primary strictly subject-disjoint split (`strict_inter_patient`):

- **Train (18 records, 17 unique subjects, 41,128 beats):** `101, 106, 108, 109, 112, 115, 116, 118, 119, 122, 124, 201, 202, 203, 208, 215, 220, 230` (both `201` and `202` stay together in train).
- **Validation (5 records, 5 unique subjects, 12,001 beats):** `114, 205, 207, 209, 223`.
- **Held-out Test `DS2_strict` (21 records, 21 unique subjects, 47,550 beats):** `100, 103, 105, 111, 113, 117, 121, 123, 200, 210, 212, 213, 214, 219, 221, 222, 228, 231, 232, 233, 234`.
- **Subject overlap across all partition pairs:** `0` (verified by `tests/test_splits.py`).

| Partition | Records | Subjects | Total Beats | N | S | V | F |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 18 | 17 | 41,128 | 37,312 | 421 | 3,009 | 386 |
| Validation | 5 | 5 | 12,001 | 10,596 | 578 | 798 | 29 |
| Held-Out Test (`DS2_strict`) | 21 | 21 | 47,550 | 42,180 | 1,782 | 3,201 | 387 |

The traditional `de_chazal` split is also implemented in `src/ecg_classifier/data/splits.py` for literature comparison and explicitly flags the `201_202` subject overlap.

## 9. Class imbalance problem

Normal (`N`) beats make up 90.7% of the training split, while `S` (1.0%), `V` (7.3%), and `F` (0.9%) are rare. Standard unweighted cross-entropy minimizes average loss per beat, so the gradient is dominated by `N`. Weighted cross-entropy scales each class's log-loss by a training-only weight `w_c`:

`L(z, y) = -w_y * log( exp(z_y) / sum_j exp(z_j) )`

With inverse-frequency weighting derived strictly from training counts (`w_c = N_train / (4 * N_c)`, normalized to mean 1.0), the final training weights are:

`w = [N: 0.020132, S: 1.784225, V: 0.249637, F: 1.946006]`

Neither validation nor test sets are ever resampled or used to compute weights.

## 10. Training procedure and validation-only ablations

Before touching the held-out test set, five configurations were compared strictly on the 5-subject validation partition (`scripts/ablate.py`, AdamW `lr=1e-3`, weight decay `1e-4`, `ReduceLROnPlateau` on validation macro F1, early stopping):

| Ablation (Validation Only) | Bandpass 0.5-40 Hz | Imbalance Strategy | Best Epoch | Val Macro F1 | Val Bal Acc | Val MCC | Val F1 (N / S / V / F) |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| `bandpass_unweighted` | Yes | Unweighted CE | 17 | 0.4373 | 0.4394 | 0.6144 | 0.966 / 0.007 / 0.776 / 0.000 |
| `bandpass_sqrt_inverse` | Yes | Sqrt-Inverse CE | 8 | 0.4218 | 0.4015 | 0.3236 | 0.898 / 0.103 / 0.686 / 0.000 |
| `bandpass_inverse` (selected) | Yes | Inverse-Freq CE | 9 | 0.4240 | 0.4968 | 0.3835 | 0.871 / 0.355 / 0.470 / 0.000 |
| `bandpass_weighted_sampler` | Yes | WeightedRandomSampler | 8 | 0.4118 | 0.4247 | 0.2903 | 0.849 / 0.208 / 0.590 / 0.000 |
| `raw_sqrt_inverse` | No | Sqrt-Inverse CE | 17 | 0.4381 | 0.4176 | 0.3708 | 0.914 / 0.082 / 0.756 / 0.000 |

`bandpass_unweighted` collapsed supraventricular (`S`) detection to `0.007` F1. `bandpass_inverse` achieved the highest validation balanced accuracy (`0.4968`) and highest `S` F1 (`0.355`) and was selected for the single final held-out evaluation.

## 11. Evaluation methodology

The best validation checkpoint (epoch 9, `artifacts/checkpoints/best_cnn1d.pt`) was evaluated once on `DS2_strict` (`47,550` beats from 21 unseen subjects) alongside a majority-class sanity baseline and a balanced linear `LogisticRegression` baseline. Uncertainty is quantified via 1,000-resample patient-level cluster bootstrap (resampling the 21 subjects with replacement rather than individual beats).

## 12. Actual experimental results (held-out `DS2_strict`)

### Aggregate comparison

| Model | Accuracy | Macro F1 | Balanced Acc | MCC | Macro Precision | Macro Recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **ECGCNN1D (9,300 params)** | 0.7431 | **0.3593** | **0.4302** | **0.2904** | 0.3428 | **0.4302** |
| LogisticRegression (balanced) | 0.5486 | 0.3297 | 0.4107 | 0.1479 | 0.3559 | 0.4107 |
| Majority-Class Baseline (`N`) | 0.8871 | 0.2350 | 0.2500 | 0.0000 | 0.2218 | 0.2500 |

Patient-level 95% bootstrap confidence intervals for `ECGCNN1D` across the 21 test subjects:

- Macro F1: `0.3593` (95% CI `[0.2798, 0.4247]`)
- Balanced Accuracy: `0.4302` (95% CI `[0.3869, 0.4850]`)
- MCC: `0.2904` (95% CI `[0.0783, 0.5151]`)

### Per-class held-out performance (`ECGCNN1D`)

| Class | Support | Precision | Recall (Sensitivity) | Specificity | F1-Score | 95% Subject Bootstrap F1 CI |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `N` | 42,180 | 0.9412 | 0.7663 | 0.6236 | 0.8448 | `[0.7574, 0.9180]` |
| `S` | 1,782 | 0.0084 | 0.0264 | 0.8790 | 0.0128 | `[0.0005, 0.0357]` |
| `V` | 3,201 | 0.4199 | 0.9256 | 0.9077 | 0.5778 | `[0.3044, 0.7932]` |
| `F` | 387 | 0.0018 | 0.0026 | 0.9880 | 0.0021 | `[0.0000, 0.0137]` |

**Key scientific takeaway:** On strictly unseen patients, the morphology-only 1D CNN achieves `92.6%` sensitivity and `90.8%` specificity on ventricular ectopic (`V`) beats and beats both baselines on Macro F1, Balanced Accuracy, and MCC. However, `S` (`2.6%` recall) and `F` (`0.3%` recall) remain near floor because (1) supraventricular ectopic beats share near-normal QRS morphology and are primarily distinguished by prematurity (RR-interval timing, absent from single-beat windows), and (2) `F` beats are heavily concentrated in single individuals (record `208` holds 373/386 training `F` beats; record `213` holds 362/387 test `F` beats).

## 13. Visualizations

<table>
  <tr>
    <td><img src="docs/figures/confusion_matrix.png" width="380" alt="Confusion Matrix"/></td>
    <td><img src="docs/figures/per_class_metrics.png" width="380" alt="Per-Class Metrics"/></td>
  </tr>
  <tr>
    <td align="center">Held-out confusion matrix (counts and row recall %)</td>
    <td align="center">Held-out per-class precision, recall, specificity, F1</td>
  </tr>
  <tr>
    <td><img src="docs/figures/macro_f1_curve.png" width="380" alt="Macro F1 Curve"/></td>
    <td><img src="docs/figures/correct_examples.png" width="380" alt="1D Grad-CAM Examples"/></td>
  </tr>
  <tr>
    <td align="center">Training and validation Macro F1 progression</td>
    <td align="center">Held-out beats with 1D Grad-CAM attribution</td>
  </tr>
</table>

All 8 figures (`confusion_matrix.png`, `class_distribution.png`, `per_class_metrics.png`, `training_loss.png`, `macro_f1_curve.png`, `waveform_examples.png`, `correct_examples.png`, `misclassified_examples.png`) are regenerated by `scripts/evaluate.py` under `artifacts/figures/`.

## 14. Limitations

1. **No RR-interval rhythm features in the primary CNN:** Adding pre-RR, post-RR, and local average RR ratios is the single highest-leverage improvement for `S` and `F` inter-patient recall.
2. **Pre-annotated R-peaks required:** Inference expects an already-segmented 256-sample beat at 360 Hz; no standalone QRS detector is bundled.
3. **Single-lead MLII only:** Discards the second precordial channel available in MIT-BIH.
4. **Small subject sample size:** 21 unseen test subjects produce wide subject-level confidence intervals on rare classes.

## 15. Setup instructions (fresh Linux or macOS CPU environment)

```bash
git clone https://github.com/definitelynotguru/ecg-heartbeat-classifier.git
cd ecg-heartbeat-classifier
python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
# For Linux CPU-only PyTorch wheels (optional if default pip wheel is acceptable):
# pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
```

## 16. Training instructions

```bash
# 1. Download, audit, filter, segment, and cache MIT-BIH partitions
python scripts/prepare_data.py --config configs/default.yaml

# 2. (Optional) Run validation-only filtering and class-imbalance ablations
python scripts/ablate.py

# 3. Train the lightweight 1D CNN on CPU
python scripts/train.py --config configs/default.yaml
```

## 17. Evaluation and test instructions

```bash
# Run single held-out evaluation on DS2_strict + baselines + 1,000-resample subject bootstrap + figures
python scripts/evaluate.py --config configs/default.yaml --n-bootstrap 1000

# Run unit tests and end-to-end smoke test
pytest -v
python scripts/smoke_test.py
```

## 18. Interactive demo instructions

```bash
streamlit run app.py
```

The dashboard provides four sections: **Overview**, **ECG Explorer** (with live 1D Grad-CAM overlay on any held-out beat), **Model Performance**, and **Prediction Demo** (single 256-sample beat inference on CPU).

## 19. Research references

1. Moody, G. B., and Mark, R. G. (2001). The impact of the MIT-BIH Arrhythmia Database. *IEEE Engineering in Medicine and Biology Magazine*, 20(3), 45-50. https://physionet.org/content/mitdb/1.0.0/
2. ANSI/AAMI EC57:1998/(R)2008. Testing and reporting performance results of cardiac rhythm and ST segment measurement algorithms.
3. de Chazal, P., O'Dwyer, M., and Reilly, R. B. (2004). Automatic classification of heartbeats using ECG morphology and heartbeat interval features. *IEEE Transactions on Biomedical Engineering*, 51(7), 1196-1206.
4. Luz, E. J. S., Schwartz, W. R., Camara-Chavez, G., and Menotti, D. (2016). ECG-based heartbeat classification for arrhythmia detection: A survey. *Computer Methods and Programs in Biomedicine*, 127, 144-164.
5. Silva, G. A. L., et al. (2026). A systematic review of ECG arrhythmia classification: embedded feasibility, adherence to standards, and fair evaluation. *Research on Biomedical Engineering*, 42(3). https://link.springer.com/article/10.1007/s42600-026-00485-z
6. WFDB Python Package. https://wfdb.io/software/python.html
7. PyTorch Documentation. https://pytorch.org/get-started/locally/
