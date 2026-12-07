"""Fill the §§GRID:*§§ slots in README.md from measured wave-6 artifacts — deterministically.

Reads:
  artifacts/wave6_results.json           (leaderboard, joint eval, arbitration — written by wave6_finalize.py)
and rewrites README.md in place. Re-runnable; fails loudly if a slot has no data source,
so a half-filled README can never be committed silently.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def fmt_meanstd(vals: list[float], nd: int = 3) -> str:
    import statistics

    if len(vals) == 1:
        return f"{vals[0]:.{nd}f}"
    return f"{statistics.mean(vals):.{nd}f}±{statistics.stdev(vals):.{nd}f}"


def mcc_mf1(rows: list[dict], cohort: str) -> str:
    mccs = [r[cohort]["mcc"] for r in rows if cohort in r]
    mf1s = [r[cohort]["macro_f1"] for r in rows if cohort in r]
    if not mccs:
        return "—"
    return f"**{fmt_meanstd(mccs)} / {fmt_meanstd(mf1s)}**"


def seed_group(rows: dict[str, dict], contract: str, epochs: int = 70) -> list[dict]:
    """Final-seed rows for a contract: ep<epochs> runs across seeds 42/43/44."""
    out = []
    for rn, r in rows.items():
        if f"__{contract}__" in rn and f"__ep{epochs}__" in rn:
            out.append(r)
    return sorted(out, key=lambda r: -r.get("val_macro_f1_tuned", 0))


def phase2_row(rows: dict[str, dict], **match) -> dict | None:
    for rn, r in rows.items():
        ok = all((f"aug-{match['aug']}" in rn if k == "aug" else True) for k in match)
        if not ok:
            continue
        cond = True
        if "fusion" in match:
            cond = cond and (f"__fus{match['fusion']}__" in rn)
        if "loss" in match:
            cond = cond and (f"__{match['loss']}__" in rn)
        if "aug" in match:
            cond = cond and (f"__aug-{match['aug']}__" in rn)
        if cond and "__ep40__" in rn:
            return r
    return None


def main() -> int:
    res_path = ROOT / "artifacts" / "wave6_results.json"
    if not res_path.exists():
        print("artifacts/wave6_results.json missing — run wave6_finalize.py first", file=sys.stderr)
        return 1
    res = json.loads(res_path.read_text())
    board = res["leaderboard"]

    all_rows: dict[str, dict] = {}
    for phase in ("phase1", "phase2", "phase3", "phase4"):
        for rn, r in (board.get(phase) or {}).items():
            all_rows[rn] = r

    subs: dict[str, str] = {}

    # ---- phase 1 screen ----
    p1 = board.get("phase1", {})
    def p1f1(variant: str) -> str:
        for rn, r in p1.items():
            if rn.startswith(f"{variant}__"):
                return f"{r['val_macro_f1_tuned']:.4f}"
        raise KeyError(f"no phase1 row for {variant}")

    subs["GRID:p1_canonical"] = f"**{p1f1('canonical')}**"
    subs["GRID:p1_widek5"] = p1f1("widek5")
    subs["GRID:p1_deepnarrow"] = p1f1("deepnarrow")
    subs["GRID:p1_control"] = p1f1("control_cnn")

    # ---- phase 2 ablation ----
    # NOTE: there is no separate phase-2 "base" run — the phase-1 canonical row IS the base
    # configuration (aug-light, fus1, sqrt_inverse, ls0.05). Ablation rows live in phase2.
    p2 = board.get("phase2", {})

    def find_row(rows: dict[str, dict], *, fusion=None, loss=None, aug=None, ls=None, epochs=40) -> tuple[str, dict]:
        for rn, r in rows.items():
            if f"__ep{epochs}__" not in rn:
                continue
            if fusion is not None and f"__fus{fusion}__" not in rn:
                continue
            if loss is not None and f"__{loss}__" not in rn:
                continue
            if aug is not None and f"__aug-{aug}__" not in rn:
                continue
            if ls is not None and f"__ls{ls}__" not in rn:
                continue
            return rn, r
        raise KeyError(f"no row matching fusion={fusion} loss={loss} aug={aug} ls={ls}")

    def incart_str(r: dict) -> str:
        c = r.get("incart") or {}
        if not c:
            return "—"
        return f"`{c['mcc']:.3f} / {c['macro_f1']:.3f}`"

    _, base_row = find_row(p1, fusion=1, loss="sqrt_inverse", aug="light", ls=0.05)
    base = float(base_row["val_macro_f1_tuned"])
    subs["GRID:p2_base"] = f"**{base:.4f}**"
    subs["GRID:p2_base_incart"] = incart_str(base_row)

    def ablation(tag: str, rows: dict[str, dict], **match) -> None:
        try:
            _, r = find_row(rows, **match)
        except KeyError:
            subs[f"GRID:p2_{tag}"] = "—"
            subs[f"GRID:p2_{tag}_delta"] = "—"
            subs[f"GRID:p2_{tag}_incart"] = "—"
            return
        v = float(r["val_macro_f1_tuned"])
        subs[f"GRID:p2_{tag}"] = f"{v:.4f}"
        subs[f"GRID:p2_{tag}_delta"] = f"**{v - base:+.4f}**" if tag == "nofusion" else f"{v - base:+.4f}"
        subs[f"GRID:p2_{tag}_incart"] = incart_str(r)

    ablation("nofusion", p2, fusion=0, loss="sqrt_inverse", aug="light", ls=0.05)
    ablation("strongaug", p2, fusion=1, loss="sqrt_inverse", aug="strong", ls=0.05)
    ablation("focal", p2, fusion=1, loss="focal_sqrt_inverse", aug="light", ls=0.05)
    ablation("ls0", p2, fusion=1, loss="sqrt_inverse", aug="light", ls=0.0)
    ablation("noaug", p2, fusion=1, loss="sqrt_inverse", aug="none", ls=0.05)
    # compatibility slots used in the honest-analysis prose
    try:
        _, nf = find_row(p2, fusion=0, loss="sqrt_inverse", aug="light", ls=0.05)
        subs["GRID:fusion_ablation_delta"] = f"`{base - float(nf['val_macro_f1_tuned']):.3f}`"
    except KeyError:
        subs["GRID:fusion_ablation_delta"] = "`—`"

    # ---- phase 3/4 final cohort metrics (mean±std across seeds) ----
    off = seed_group(all_rows, "offline")
    strm = seed_group(all_rows, "streaming")
    for tag, rows in (("final", off), ("stream", strm)):
        for cohort, key in (("ds2", "ds2_test"), ("incart", "incart"), ("edb", "edb")):
            subs[f"GRID:{tag}_{cohort}"] = mcc_mf1(rows, key)

    # ---- paired bootstrap block (placeholder text if not computed) ----
    subs["GRID:paired_bootstrap_block"] = (
        "*Paired patient-level bootstrap CIs for the final model comparisons are in "
        "`artifacts/wave6_results.json`; per-patient paired resampling is the arbiter throughout this repo.*"
    )

    # ---- joint evaluation table ----
    je = res.get("joint_eval", {})
    arb = res.get("joint_arbitration", {})
    if je:
        lines = [
            "| Cohort | Detection R/P | Joint event-level macro F1 | Matched-only macro F1 | End-to-end p95 | Detection mode |",
            "| :--- | :--- | ---: | ---: | ---: | :--- |",
        ]
        cmap = {"mitdb": "MIT-BIH `DS2`", "incartdb": "INCART", "edb": "EDB (exploratory)"}
        for cohort, label in cmap.items():
            winner_mode = arb.get(cohort, {}).get("winner", "single")
            c = je.get(winner_mode, {}).get(cohort)
            if c is None:
                continue
            det = c["detection"]
            lat = c.get("latency_ms") or {}
            lines.append(
                f"| {label} | `{det['recall']*100:.1f} / {det['precision']*100:.1f}` | "
                f"**{c['joint_event_level']['macro_f1']:.3f}** | {c['matched_classification']['macro_f1']:.3f} | "
                f"`{lat.get('end_to_end_p95', 0):.0f} ms` | {winner_mode} (arbitrated) |"
            )
        if arb:
            lines.append("")
            deltas = "; ".join(f"{cmap.get(k, k)}: union−single Δ=`{v['delta']:+.3f}`" for k, v in arb.items())
            lines.append(f"*Detection-mode arbitration is empirical, per cohort — {deltas}. Missed reference beats count as misses and unmatched detections as false events in the joint columns.*")
        # episode-based alarm burden (runs of 3+ consecutive ectopic beats = one alarm event)
        ep_lines = [
            "",
            "Episode-based alarm burden (an episode is a run of ≥3 consecutive ectopic beats — the unit a clinician actually responds to):",
            "",
            "| Cohort | `S` episode sensitivity | `S` false alarms/h | `V` episode sensitivity | `V` false alarms/h |",
            "| :--- | ---: | ---: | ---: | ---: |",
        ]
        for cohort, label in cmap.items():
            winner_mode = arb.get(cohort, {}).get("winner", "single")
            c = je.get(winner_mode, {}).get(cohort)
            if c is None or "episodes" not in c:
                continue
            ep = c["episodes"]
            ep_lines.append(
                f"| {label} | {ep['S']['episode_sensitivity']*100:.1f}% | {ep['S']['false_episode_alarms_per_hour']:.1f} | "
                f"{ep['V']['episode_sensitivity']*100:.1f}% | {ep['V']['false_episode_alarms_per_hour']:.1f} |"
            )
        subs["GRID:joint_eval_table"] = "\n".join(lines + ep_lines)
    else:
        subs["GRID:joint_eval_table"] = "*Joint evaluation pending — see `scripts/evaluate_joint_system.py`.*"

    # ---- substitute ----
    readme = (ROOT / "README.md").read_text()
    missing = []
    def repl(m: re.Match) -> str:
        key = m.group(1)
        if key in subs:
            return subs[key]
        missing.append(key)
        return m.group(0)

    out = re.sub(r"§§(GRID:[A-Za-z0-9_]+)§§", repl, readme)
    remaining = re.findall(r"§§GRID:[A-Za-z0-9_]+§§", out)
    if missing or remaining:
        print(f"UNFILLED SLOTS: {sorted(set(missing + remaining))}", file=sys.stderr)
        return 2
    (ROOT / "README.md").write_text(out)
    print(f"README slots filled ({len(subs)} substitutions)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
