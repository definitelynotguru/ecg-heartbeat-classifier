# Research report for the ECG heartbeat classifier

## 1. Dataset overview

The MIT-BIH Arrhythmia Database (Moody and Mark, 2001) is the primary public benchmark for automated heartbeat classification. It is hosted on PhysioNet under the Open Data Commons Attribution License v1.0.

Key technical properties of the dataset:

- 48 two-channel ambulatory ECG recordings, each lasting slightly over 30 minutes (650,000 samples per channel).
- Collected from 47 unique subjects (25 men aged 32 to 89 years, 22 women aged 23 to 89 years) at the Beth Israel Hospital Arrhythmia Laboratory between 1975 and 1979.
- Records 201 and 202 originate from the same subject (a 68-year-old male). This single shared subject breaks strict patient isolation in the traditional de Chazal split unless handled explicitly.
- Native sampling frequency is 360 Hz, digitized at 11-bit resolution over a 10 mV range.
- Each recording is stored in WFDB format: a header file (`.hea`), a binary signal file (`.dat`), and an expert-reviewed annotation file (`.atr`).
- Every beat annotation was independently reviewed by two cardiologists, producing roughly 110,000 beat annotations across all 48 recordings, plus non-beat annotations (rhythm changes, signal quality notes, isolated QRS-like artifacts).

Channel configuration is not uniform across recordings. Modified Limb Lead II (MLII) is present in 46 of the 48 recordings. In 45 recordings, MLII is channel 0 (the upper signal). In record 114, channel 0 is V5 and MLII is channel 1. Records 102 and 104 do not contain MLII at all (they use V5 and V2 or V4), and both are paced recordings that are excluded under AAMI rules. Selecting channel 0 blindly would feed lead V5 instead of MLII for record 114.

Limitations of the dataset:

- Small subject count (47 total, 43 unique subjects after excluding the 4 paced records). Minority arrhythmia classes are heavily concentrated in a few individuals. In the held-out test set, a single record (213) accounts for over 90% of fusion beats, and record 232 accounts for the majority of supraventricular ectopic beats.
- Single-lead morphological focus. Standard MLII beat windows capture local P-QRS-T shape, but lack multi-lead spatial context and long-range RR-interval rhythm history unless explicitly added.
- Recording age and hardware. The signals were digitized from analog Holter tapes in the late 1970s, so noise profiles differ from modern wearable patches and hospital 12-lead monitors.

## 2. Annotation mapping and AAMI EC57 standard

The ANSI/AAMI EC57 recommended practice groups MIT-BIH beat symbols into five superclasses to enable standardized evaluation across studies.

| AAMI class | Description | MIT-BIH annotation symbols | Included in primary 4-class task |
| --- | --- | --- | --- |
| N | Non-ectopic (normal, bundle branch block, nodal/atrial escape) | `N`, `L`, `R`, `e`, `j` | Yes (class 0) |
| S | Supraventricular ectopic | `A`, `a`, `J`, `S` | Yes (class 1) |
| V | Ventricular ectopic (PVC, ventricular escape) | `V`, `E` | Yes (class 2) |
| F | Fusion of ventricular and normal beat | `F` | Yes (class 3) |
| Q | Unknown, paced, or fusion of paced and normal | `/`, `f`, `Q` | Excluded after audit |

Important nuance on class N: AAMI class N includes left and right bundle branch block beats (`L`, `R`) and atrial/nodal escape beats (`e`, `j`). It means non-ectopic rather than strictly healthy normal sinus rhythm.

Why four classes (N, S, V, F) instead of five (N, S, V, F, Q):

1. ANSI/AAMI EC57 recommends excluding the four paced recordings (102, 104, 107, 217) because pacemaker spikes and paced ventricular depolarization alter waveform morphology relative to intrinsic cardiac activity.
2. Once those four paced recordings are excluded, nearly all `/` and `f` annotations vanish. Across the remaining 44 records, class Q has roughly 15 beats in DS1 and 7 beats in DS2 (fewer than 35 beats total).
3. Evaluating precision, recall, and F1 on 7 test beats from a tiny handful of subjects is statistically indefensible. Treating Q as a fifth prediction class would add noise to macro-averaged metrics without supporting reliable generalization claims.
4. All Q annotations and all non-beat annotations (`+`, `~`, `|`, `[`, `!`, `]`, `x`, `"`, `s`, `T`, etc.) are explicitly counted and recorded in the dataset audit rather than silently dropped.

## 3. Signal preprocessing research

### Sampling rate

The native sampling rate of 360 Hz is retained. Resampling to 125 Hz (common in the Kaggle preprocessed CSV) discards high-frequency QRS slope detail and introduces interpolation artifacts without meaningful compute savings for a lightweight 1D CNN.

### Beat segmentation window

A normal cardiac cycle at 60 to 100 beats per minute lasts 600 to 1000 ms. Around the R-peak:

- The PR interval (onset of P-wave to R-peak) typically spans 120 to 200 ms. A pre-R window of 90 samples (250.0 ms at 360 Hz) captures the full P-wave and PR segment.
- The QRS complex plus ST segment and T-wave typically spans 350 to 440 ms after the R-peak. A post-R window of 166 samples (461.1 ms at 360 Hz) captures ventricular depolarization and repolarization.
- Total window length is 256 samples (711.1 ms). Using 256 samples also divides cleanly by 2 across pooling layers (256 to 128 to 64).

Boundary handling: Beats whose `[r_peak - 90, r_peak + 166)` window falls outside `[0, signal_length)` occur only at the very first or last second of a 30-minute recording (fewer than 0.1% of all beats). Dropping incomplete boundary segments avoids artificial edge padding plateaus, while edge padding (`np.pad(..., mode="edge")`) is supported as a configurable option and verified in unit tests. Every dropped or padded beat is logged in the dataset audit.

### Filtering

ECG signals contain two primary noise bands:

- Low-frequency baseline wander below 0.5 Hz from respiration and electrode-skin impedance shifts.
- High-frequency muscle artifact (EMG) and 50/60 Hz powerline interference above 40 Hz.

A 4th-order zero-phase Butterworth bandpass filter (`scipy.signal.butter` in SOS form with `scipy.signal.sosfiltfilt`) with passband 0.5 Hz to 40.0 Hz removes baseline wander and powerline noise while introducing zero phase distortion, preserving symmetric QRS and T-wave alignment. Over-filtering (for example, raising the high-pass cutoff above 1 Hz or lowering the low-pass cutoff below 25 Hz) can distort ST-segment elevation and blunt sharp R-peaks. We will compare raw waveforms against 0.5 to 40 Hz bandpass-filtered waveforms directly on the validation split before locking the preprocessing choice.

### Normalization

Inter-patient ECG amplitude varies substantially due to electrode placement, chest wall anatomy, and gain differences. Per-window z-score normalization:

`x_norm = (x - mean(x)) / (std(x) + 1e-8)`

has two advantages:

1. Zero data leakage. Statistics are computed strictly inside each individual 256-sample beat window, so neither training nor test global distributions leak across splits.
2. Amplitude and DC-offset invariance. The CNN focuses on relative waveform shape across patients.

As a limitation, per-window z-score normalization discards absolute voltage amplitude (in mV), which can occasionally help separate low-amplitude ectopic beats from high-amplitude QRS complexes.

## 4. Dataset split methodology

### Why intra-patient random splits fail

Randomly splitting heartbeats across train and test sets places beats from the same patient in both partitions. Because each person has a distinct baseline QRS morphology and electrode orientation, a CNN can memorize patient identity rather than arrhythmia morphology. Published studies using intra-patient random splits frequently report 98% to 99% accuracy and over 90% macro F1, while failing to generalize when tested on unseen patients (de Chazal et al., 2004; Luz et al., 2016; Silva et al., 2026).

### Traditional de Chazal DS1/DS2 split and the 201/202 exception

De Chazal et al. (2004) divided the 44 non-paced recordings into two 22-record sets:

- Traditional DS1 (22 records): `101, 106, 108, 109, 112, 114, 115, 116, 118, 119, 122, 124, 201, 203, 205, 207, 208, 209, 215, 220, 223, 230`
- Traditional DS2 (22 records): `100, 103, 105, 111, 113, 117, 121, 123, 200, 202, 210, 212, 213, 214, 219, 221, 222, 228, 231, 232, 233, 234`

However, records 201 and 202 come from the same patient. Putting 201 in DS1 and 202 in DS2 makes the traditional split record-disjoint rather than strictly subject-disjoint.

### Primary strictly subject-disjoint split

For the primary evaluation protocol in this project:

- Excluded paced records (4): `102, 104, 107, 217`.
- Development pool `DS1_strict` (23 records, 22 unique subjects): traditional DS1 plus record `202`, so subject `201_202` stays intact inside the development pool.
- Held-out test set `DS2_strict` (21 records, 21 unique subjects): traditional DS2 minus record `202`.
- Train/validation split inside `DS1_strict`: grouped by subject ID (keeping `201` and `202` in the same partition) and stratified across subjects so that both training and validation partitions contain representative N, S, V, and F beats. Specifically, we assign 17 unique subjects (18 records, including `201` and `202`) to training and 5 unique subjects (5 records) to validation.
- Automated unit tests enforce zero subject overlap across train, validation, and test partitions.

The traditional `de_chazal` split is also implemented as a configurable option for literature comparison and explicitly labeled as record-disjoint with the 201/202 subject overlap disclosed.

## 5. Class imbalance research

Across the 44 non-paced MIT-BIH records, approximate class proportions are:

- N: ~89.5%
- V: ~7.0%
- S: ~2.7%
- F: ~0.8%

A trivial majority-class model predicting N for every beat achieves roughly 89% accuracy while missing 100% of arrhythmias.

Standard mitigation strategies:

1. **Unweighted cross-entropy**: optimizes overall accuracy and typically yields high precision on N and V, but weak recall on S and F.
2. **Inverse-frequency weighted cross-entropy** (`w_c = N_total / (K * N_c)`): strongly upweights rare classes (for example, F receives weight > 30x relative to N). In inter-patient ECG tasks, extreme weights often cause high false-positive rates on F and S, destabilizing gradients and lowering precision and macro F1.
3. **Power-damped weighted cross-entropy** (`w_c = (N_total / (K * N_c))^alpha`, with `alpha = 0.5`, normalized so mean weight equals 1.0): moderates the weight ratio (square-root scaling gives roughly 10x rather than 100x weight on F), improving minority recall without collapsing precision.
4. **WeightedRandomSampler**: oversamples minority beats in each training batch while keeping unweighted cross-entropy. Can overfit to the handful of minority-class subjects in the training split if not regularized.

All class weights and sampler weights must be computed strictly from the training partition. Validation and held-out test partitions are never resampled or reweighted. We will compare unweighted cross-entropy, full inverse-frequency weighted cross-entropy, power-damped weighted cross-entropy (`alpha = 0.5`), and `WeightedRandomSampler` on the validation set to select the final loss configuration.

## 6. CNN architecture justification

A 1D CNN operates directly on raw numerical ECG waveforms of shape `(batch, 1, 256)`. Each 1D convolutional filter slides across the time axis and computes local dot products with the waveform. Early layers act as learnable matched filters for local morphological primitives (QRS sharp slopes, R-peak polarity, inverted T-waves, P-wave absence). Deeper layers combine those features over wider receptive fields to distinguish supraventricular ectopic shapes, wide bizarre ventricular QRS complexes, and fusion morphologies.

Converting 1D ECG signals into 2D images for a 2D CNN wastes memory and compute while discarding exact numerical scale.

Architecture design for CPU-only execution (target: Ryzen 3 3200G-class CPU, 16 GB RAM):

- Three convolutional blocks (`1 -> 16 -> 32 -> 64` channels) with kernel sizes `7 -> 5 -> 3`, BatchNorm1d, ReLU, and MaxPool1d(2) after blocks 1 and 2.
- AdaptiveAvgPool1d(1) global average pooling to aggregate temporal features without a parameter-heavy flatten-to-dense layer.
- Dropout (`p = 0.3`) followed by a single linear classification head (`64 -> 4` logits).
- No softmax inside `forward()`, keeping outputs directly compatible with `torch.nn.CrossEntropyLoss`.
- Total trainable parameters: ~10,000 (under 50 KB in float32), enabling fast CPU training (seconds per epoch) and sub-millisecond single-beat inference.

We also verify whether a compact 1D residual block adds validation macro F1 value or if the plain 3-block 1D CNN performs equally well with fewer parameters.

## 7. Evaluation metric justification

Following AAMI EC57 and Silva et al. (2026), accuracy alone is misleading under 89% class dominance. Every evaluation reports:

Primary aggregate metrics:

- **Macro F1** (primary checkpoint selection metric): unweighted mean of per-class F1 across N, S, V, and F. Forces the model to perform on rare ectopic and fusion beats.
- **Balanced accuracy** (macro recall): unweighted mean of per-class sensitivity.
- **Matthews correlation coefficient (MCC)**: multi-class correlation coefficient robust to severe class imbalance.
- **Macro precision** and **macro recall**.
- **Overall accuracy**: reported for completeness and literature comparison, never used alone for model selection.

Per-class metrics (for N, S, V, F):

- Precision (positive predictive value)
- Recall (sensitivity)
- Specificity (`TN / (TN + FP)` in one-vs-rest framing)
- F1-score
- Support (exact beat count)

Clinically and methodologically, S and V recall and precision are scrutinized closely because missing ectopic beats is far more consequential than correctly classifying the dominant N class.

## 8. Limitations and risks

1. **Not a medical device**: This is an experimental beat-level research model. It uses pre-annotated R-peaks from MIT-BIH and does not perform clinical diagnosis, patient triage, or real-time QRS detection.
2. **No RR-interval rhythm context in the primary waveform-only CNN**: Supraventricular ectopic beats (`S`) often have a near-normal QRS morphology and are primarily distinguished by prematurity (shortened preceding RR interval). A morphology-only 256-sample window therefore has an inherent ceiling on S recall and precision.
3. **Subject concentration in MIT-BIH**: Only 21 unseen subjects exist in `DS2_strict`, and a handful of subjects dominate S and F counts. Single-subject morphology quirks cause large variance in F and S metrics.
4. **Single-lead limitation**: Using MLII only excludes information from the second precordial lead (typically V1, V2, V4, or V5).

## 9. Source list

1. Moody, G. B., and Mark, R. G. (2001). The impact of the MIT-BIH Arrhythmia Database. *IEEE Engineering in Medicine and Biology Magazine*, 20(3), 45-50. PhysioNet dataset page: https://physionet.org/content/mitdb/1.0.0/
2. ANSI/AAMI EC57:1998/(R)2008 and EC57:2012. Testing and reporting performance results of cardiac rhythm and ST segment measurement algorithms. Association for the Advancement of Medical Instrumentation.
3. de Chazal, P., O'Dwyer, M., and Reilly, R. B. (2004). Automatic classification of heartbeats using ECG morphology and heartbeat interval features. *IEEE Transactions on Biomedical Engineering*, 51(7), 1196-1206. https://doi.org/10.1109/TBME.2004.827359
4. Luz, E. J. S., Schwartz, W. R., Camara-Chavez, G., and Menotti, D. (2016). ECG-based heartbeat classification for arrhythmia detection: A survey. *Computer Methods and Programs in Biomedicine*, 127, 144-164. https://doi.org/10.1016/j.cmpb.2015.12.008
5. Silva, G. A. L., Silva, P. H. L., Moreira, G. J. P., Freitas, V. L. S., Gertrudes, J. C., and Luz, E. J. S. (2026). A systematic review of ECG arrhythmia classification: embedded feasibility, adherence to standards, and fair evaluation. *Research on Biomedical Engineering*, 42(3). https://link.springer.com/article/10.1007/s42600-026-00485-z
6. WFDB Python Package Documentation. Laboratory for Computational Physiology, MIT. https://wfdb.io/software/python.html
7. PyTorch Installation and Documentation. https://pytorch.org/get-started/locally/

## 10. Final recommended experimental methodology

1. **Data acquisition**: Download all 48 MIT-BIH recordings via `wfdb.dl_database("mitdb", ...)` and audit every record, channel, duration, sampling rate, and annotation symbol.
2. **Exclusion and labeling**: Exclude paced records `102, 104, 107, 217` (configurable). Map beat annotations to 4 AAMI classes (`N, S, V, F`); log Q and all non-beat annotations explicitly.
3. **Channel selection**: Select `MLII` by channel name (fallback list configurable), logging the exact lead selected per record (handling record 114 where MLII is channel 1).
4. **Segmentation and preprocessing**: Extract 256-sample windows (90 pre-R, 166 post-R) at native 360 Hz. Compare raw vs 0.5 to 40 Hz 4th-order zero-phase Butterworth bandpass filter on validation, with per-window z-score normalization. Cache processed NumPy arrays and metadata hash on disk.
5. **Subject-disjoint splitting**: Primary split moves record `202` into `DS1_strict` (23 records, 22 subjects) and holds out `DS2_strict` (21 records, 21 subjects). Split `DS1_strict` into 17 train subjects (18 records, keeping 201 and 202 together) and 5 validation subjects (5 records). Enforce zero subject overlap via automated tests.
6. **Baselines and model**: Train a majority-class baseline, a lightweight classical ML baseline (Logistic Regression with L2 regularization on standardized beat segments), and the 3-block lightweight 1D CNN (`1 -> 16 -> 32 -> 64`, ~10k parameters) on CPU.
7. **Imbalance handling**: Compare unweighted CE, inverse-frequency weighted CE, power-damped weighted CE (`alpha = 0.5`), and `WeightedRandomSampler` on the validation set using weights derived strictly from the training split.
8. **Model selection and single test evaluation**: Select the final configuration and checkpoint strictly by validation macro F1 with early stopping. Evaluate the chosen checkpoint once on `DS2_strict` and report all aggregate and per-class metrics, confusion matrix, learning curves, and waveform visualizations.
