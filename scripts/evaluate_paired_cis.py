"""P1: Compute paired patient-level bootstrap difference CIs (vs CNN 3.1 raw) and 3-seed Fusion mean +/- std."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np

from ecg_classifier.config import load_config
from ecg_classifier.data.dataset import BeatPartition, load_partition, prepare_datasets
from ecg_classifier.evaluation.bootstrap import paired_patient_bootstrap_diff_ci
from ecg_classifier.inference.predict import ECGPredictor
from ecg_classifier.models.sequence_tcn import load_sequence_checkpoint, predict_mean_ensemble
from ecg_classifier.training.checkpoints import load_checkpoint

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("evaluate_paired_cis")


def _run_paired_for_partition(name: str, part: BeatPartition, seed: int = 42) -> dict[str, Any]:
    encoder, _ = load_checkpoint(Path("artifacts/checkpoints/cross_db_cnn1d.pt"), device="cpu")
    tcn, _ = load_sequence_checkpoint(Path("artifacts/checkpoints/cross_db_seq_tcn.pt"), device="cpu")
    ens_pred, _, cnn_probs, tcn_probs = predict_mean_ensemble(encoder, tcn, part, tcn_weight=0.5, device="cpu")
    cnn_pred = np.argmax(cnn_probs, axis=1).astype(np.int64)
    tcn_pred = np.argmax(tcn_probs, axis=1).astype(np.int64)

    fus_model = ECGPredictor.from_checkpoint(Path("artifacts/checkpoints/wave4_fusion_cnn1d.pt"), device="cpu")
    fus_pred, _ = fus_model.predict_batch(
        part.waveform_tensor_array(use_template_channel=True),
        rr_features=part.aux_feature_array(use_template_scalars=True),
    )

    out = {
        "tcn_3_2_vs_cnn_3_1": paired_patient_bootstrap_diff_ci(part.y, cnn_pred, tcn_pred, part.subject_ids, n_bootstrap=1000, seed=seed),
        "ensemble_4_1_vs_cnn_3_1": paired_patient_bootstrap_diff_ci(part.y, cnn_pred, ens_pred, part.subject_ids, n_bootstrap=1000, seed=seed),
        "fusion_4_2_vs_cnn_3_1": paired_patient_bootstrap_diff_ci(part.y, cnn_pred, fus_pred, part.subject_ids, n_bootstrap=1000, seed=seed),
        "ensemble_4_1_vs_tcn_3_2": paired_patient_bootstrap_diff_ci(part.y, tcn_pred, ens_pred, part.subject_ids, n_bootstrap=1000, seed=seed),
    }
    print(f"=== PAIRED PATIENT BOOTSTRAP DIFF CIs: {name} ({len(set(part.subject_ids.tolist()))} subjects) ===")
    for comp, res in out.items():
        mcc = res["overall"]["mcc"]
        mf1 = res["overall"]["macro_f1"]
        print(
            f"  {comp:26s} | dMCC={mcc['point_diff']:+.4f} [{mcc['ci_low']:+.4f}, {mcc['ci_high']:+.4f}] (P>0={mcc['prob_b_better']:.2f}) | "
            f"dMF1={mf1['point_diff']:+.4f} [{mf1['ci_low']:+.4f}, {mf1['ci_high']:+.4f}] (P>0={mf1['prob_b_better']:.2f})"
        )
    return out


def _summarize_fusion_3seed() -> dict[str, Any]:
    fus_eval = json.loads(Path("artifacts/metrics/wave4_fusion_evaluation.json").read_text(encoding="utf-8"))
    summary: dict[str, Any] = {}
    for split in ("ds2_strict", "incart"):
        accs = [fus_eval["results"][str(s)][split]["overall"]["accuracy"] for s in (42, 43, 44)]
        mf1s = [fus_eval["results"][str(s)][split]["overall"]["macro_f1"] for s in (42, 43, 44)]
        mccs = [fus_eval["results"][str(s)][split]["overall"]["mcc"] for s in (42, 43, 44)]
        s_se = [fus_eval["results"][str(s)][split]["ec57_gross"]["S"]["Se"] for s in (42, 43, 44)]
        s_pp = [fus_eval["results"][str(s)][split]["ec57_gross"]["S"]["+P"] for s in (42, 43, 44)]
        v_se = [fus_eval["results"][str(s)][split]["ec57_gross"]["V"]["Se"] for s in (42, 43, 44)]
        v_pp = [fus_eval["results"][str(s)][split]["ec57_gross"]["V"]["+P"] for s in (42, 43, 44)]
        f_se = [fus_eval["results"][str(s)][split]["ec57_gross"]["F"]["Se"] for s in (42, 43, 44)]
        f_pp = [fus_eval["results"][str(s)][split]["ec57_gross"]["F"]["+P"] for s in (42, 43, 44)]
        summary[split] = {
            "accuracy": {"mean": round(float(np.mean(accs)), 4), "std": round(float(np.std(accs, ddof=1)), 4)},
            "macro_f1": {"mean": round(float(np.mean(mf1s)), 4), "std": round(float(np.std(mf1s, ddof=1)), 4)},
            "mcc": {"mean": round(float(np.mean(mccs)), 4), "std": round(float(np.std(mccs, ddof=1)), 4)},
            "S_Se": {"mean": round(float(np.mean(s_se)), 4), "std": round(float(np.std(s_se, ddof=1)), 4)},
            "S_PP": {"mean": round(float(np.mean(s_pp)), 4), "std": round(float(np.std(s_pp, ddof=1)), 4)},
            "V_Se": {"mean": round(float(np.mean(v_se)), 4), "std": round(float(np.std(v_se, ddof=1)), 4)},
            "V_PP": {"mean": round(float(np.mean(v_pp)), 4), "std": round(float(np.std(v_pp, ddof=1)), 4)},
            "F_Se": {"mean": round(float(np.mean(f_se)), 4), "std": round(float(np.std(f_se, ddof=1)), 4)},
            "F_PP": {"mean": round(float(np.mean(f_pp)), 4), "std": round(float(np.std(f_pp, ddof=1)), 4)},
        }
        print(
            f"FUSION 3-SEED MEAN +/- SD ({split}): Acc={summary[split]['accuracy']['mean']*100:.1f}%+/-{summary[split]['accuracy']['std']*100:.1f}% "
            f"MF1={summary[split]['macro_f1']['mean']:.3f}+/-{summary[split]['macro_f1']['std']:.3f} "
            f"MCC={summary[split]['mcc']['mean']:.3f}+/-{summary[split]['mcc']['std']:.3f} "
            f"F_Se={summary[split]['F_Se']['mean']*100:.1f}%+/-{summary[split]['F_Se']['std']*100:.1f}%"
        )
    return summary


def main() -> None:
    cfg = load_config("configs/default.yaml")
    mitdb_parts, _ = prepare_datasets(cfg, force_reprocess=False, download_if_missing=False)
    incart_part = load_partition(Path("data/processed/incartdb.npz"))
    edb_part = load_partition(Path("data/processed/edb.npz"))

    report = {
        "fusion_3seed_mean_std": _summarize_fusion_3seed(),
        "paired_diff_ci": {
            "ds2_strict": _run_paired_for_partition("DS2_strict", mitdb_parts["test"], seed=cfg.seed),
            "incart": _run_paired_for_partition("INCART", incart_part, seed=cfg.seed),
            "edb_exploratory": _run_paired_for_partition("EDB_exploratory", edb_part, seed=cfg.seed),
        },
    }
    out_path = Path("artifacts/metrics/wave4_paired_bootstrap_cis.json")
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
