# Implementation plan for the ECG heartbeat classifier

## 1. Core data shapes and types

Following foundational design principles, core data shapes are fixed before writing pipeline code:

- `ExperimentConfig` (frozen dataclass loaded from YAML): holds dataset paths, excluded records, channel priority, filter settings, window geometry (`pre_samples=90`, `post_samples=166`), split mode (`strict_inter_patient` or `de_chazal`), model hyperparameters, class-weighting mode, training hyperparameters, and random seed.
- `RecordAudit` (dataclass): per-recording metadata (record ID, subject ID, status, duration in seconds, sampling frequency, available channels, selected channel, total annotations, kept beats per class, excluded Q count, excluded non-beat count, dropped/padded boundary count).
- `BeatPartition` (container backed by `.npz` on disk): `X` float32 array of shape `(N_beats, 256)`, `y` int64 array of shape `(N_beats,)`, `record_ids` string array of shape `(N_beats,)`, `subject_ids` string array of shape `(N_beats,)`, `r_peaks` int64 array of shape `(N_beats,)`, `raw_symbols` string array of shape `(N_beats,)`.
- `EvaluationReport` (JSON-serializable dict): aggregate metrics, per-class metrics with exact support counts, confusion matrix, model parameter count, and split provenance.

## 2. Dataset inclusion and exclusion

- Source: PhysioNet `mitdb` (48 records, 360 Hz) downloaded locally to `data/raw/mitdb/` via `wfdb`.
- Excluded by default (configurable in `configs/default.yaml`): paced records `102, 104, 107, 217`.
- Retained records: 44 non-paced records from 43 unique subjects.
- Channel selection: priority list `["MLII", "V5", "V2", "V1", "V4"]`. All 44 non-paced records contain `MLII` (channel 0 in 43 records, channel 1 in record `114`).

## 3. Annotation mapping

Primary 4-class AAMI mapping:

- `0 -> N`: `{"N", "L", "R", "e", "j"}`
- `1 -> S`: `{"A", "a", "J", "S"}`
- `2 -> V`: `{"V", "E"}`
- `3 -> F`: `{"F"}`

Explicitly audited and excluded from classification targets:

- AAMI class `Q`: `{"/", "f", "Q"}`
- Non-beat annotations: all other WFDB symbols (`+`, `~`, `|`, `[`, `!`, `]`, `x`, `"`, `s`, `T`, etc.).

## 4. Signal preprocessing

- Sampling frequency: verify `fs == 360` Hz for every record; raise an explicit error if unexpected.
- Optional bandpass filter: 4th-order zero-phase Butterworth bandpass (`0.5` Hz to `40.0` Hz) using `scipy.signal.butter(..., output="sos")` and `scipy.signal.sosfiltfilt`. Validated against raw signal on the validation split.
- Beat segmentation: fixed 256-sample window `[r_peak - 90, r_peak + 166)` centered on the annotated R-peak (`250.0` ms pre-R, `461.1` ms post-R).
- Boundary handling: configurable `boundary_mode` (`"drop"` default, `"edge"` optional). Every dropped or padded beat is counted in the dataset audit.
- Normalization: per-window z-score `(segment - mean) / (std + 1e-8)`. Constant-zero segments are safeguarded by `eps = 1e-8`.
- Disk caching: processed partitions (`train.npz`, `val.npz`, `test.npz`), `dataset_audit.json`, and `cache_manifest.json` (containing SHA-256 hash of preprocessing + split configuration) are stored under `data/processed/` and `data/metadata/`. Stale caches are invalidated automatically when config changes.

## 5. Primary and optional dataset splits

Subject ID mapping: every record maps to its own record ID as subject ID except `201` and `202`, which both map to subject `"201_202"`.

Primary split (`strict_inter_patient`):

- **Train** (18 records, 17 subjects): `101, 106, 108, 109, 112, 115, 116, 118, 119, 122, 124, 201, 202, 203, 208, 215, 220, 230`
- **Validation** (5 records, 5 subjects): `114, 205, 207, 209, 223` (chosen from DS1 so N, S, V, and F all have meaningful support in both train and val without leaking subject `201_202`)
- **Held-out Test** (`DS2_strict`, 21 records, 21 subjects): `100, 103, 105, 111, 113, 117, 121, 123, 200, 210, 212, 213, 214, 219, 221, 222, 228, 231, 232, 233, 234`

Optional comparison split (`de_chazal`):

- Traditional 22-record DS1 (split into train/val) and 22-record DS2 (including `202`). Explicitly marked as record-disjoint with known `201/202` subject overlap.

## 6. Model architecture and baselines

Primary model (`ECGCNN1D` in `src/ecg_classifier/models/cnn1d.py`):

- Input: `(B, 1, 256)` float32 tensor.
- Block 1: `Conv1d(1, 16, kernel_size=7, padding=3)` -> `BatchNorm1d(16)` -> `ReLU` -> `MaxPool1d(2)` -> `(B, 16, 128)`
- Block 2: `Conv1d(16, 32, kernel_size=5, padding=2)` -> `BatchNorm1d(32)` -> `ReLU` -> `MaxPool1d(2)` -> `(B, 32, 64)`
- Block 3: `Conv1d(32, 64, kernel_size=3, padding=1)` -> `BatchNorm1d(64)` -> `ReLU`
- Head: `AdaptiveAvgPool1d(1)` -> `Flatten` -> `Dropout(0.3)` -> `Linear(64, 4)`
- Output: `(B, 4)` raw logits for `nn.CrossEntropyLoss`.
- Trainable parameters: 9,156 (~36 KB in float32).

Baselines:

1. **Majority-class baseline**: predicts class `N` for all beats.
2. **Classical ML baseline**: `LogisticRegression` (with `class_weight="balanced"`, `max_iter=500`, `C=1.0`) trained on flattened 256-sample beat waveforms from the training partition.

## 7. Training and evaluation configuration

- Optimizer: `AdamW(lr=1e-3, weight_decay=1e-4)`
- Scheduler: `ReduceLROnPlateau(mode="max", factor=0.5, patience=3)` monitoring validation macro F1
- Early stopping: patience `7` epochs on validation macro F1, max `30` epochs
- Batch size: `256`
- Seed: `42` (seeded across Python, NumPy, and PyTorch)
- Validation ablation before test evaluation: compare raw vs bandpass filtering and class-imbalance methods (`unweighted`, `inverse`, `sqrt_inverse`, `weighted_sampler`) on the validation split only.
- Held-out test evaluation: run once on `DS2_strict` with the single best validation checkpoint.
- Metrics: accuracy, macro precision, macro recall, macro F1, balanced accuracy, MCC, confusion matrix, and per-class precision, recall, specificity, F1, and support.

## 8. File structure

```
ecg-heartbeat-classifier/
├── README.md
├── RESEARCH.md
├── IMPLEMENTATION_PLAN.md
├── pyproject.toml
├── .gitignore
├── configs/
│   └── default.yaml
├── data/
│   ├── raw/
│   ├── processed/
│   └── metadata/
├── src/
│   └── ecg_classifier/
│       ├── __init__.py
│       ├── config.py
│       ├── data/
│       │   ├── download.py
│       │   ├── records.py
│       │   ├── annotations.py
│       │   ├── preprocessing.py
│       │   ├── segmentation.py
│       │   ├── splits.py
│       │   └── dataset.py
│       ├── models/
│       │   └── cnn1d.py
│       ├── training/
│       │   ├── losses.py
│       │   ├── checkpoints.py
│       │   └── train.py
│       ├── evaluation/
│       │   ├── metrics.py
│       │   ├── baselines.py
│       │   ├── visualizations.py
│       │   └── evaluate.py
│       └── inference/
│           └── predict.py
├── scripts/
│   ├── prepare_data.py
│   ├── train.py
│   ├── evaluate.py
│   └── smoke_test.py
├── tests/
│   ├── test_annotations.py
│   ├── test_preprocessing.py
│   ├── test_segmentation.py
│   ├── test_splits.py
│   ├── test_model.py
│   └── test_metrics.py
├── artifacts/
│   ├── checkpoints/
│   ├── metrics/
│   └── figures/
└── app.py
```

## 9. Expected resource consumption

- Disk space: ~110 MB for raw MIT-BIH files, ~110 MB for cached float32 `.npz` partitions, < 1 MB for model checkpoints and figures.
- Peak RAM: < 400 MB (entire preprocessed dataset of ~100,000 beats x 256 float32 values is ~102 MB in memory; loaded once without duplication).
- CPU training time: ~1 to 3 seconds per epoch on modern multi-core CPU (~30 to 90 seconds for full 30-epoch run; ~2 to 5 minutes on a Ryzen 3 3200G).
- Single-beat CPU inference latency: < 1 ms.
