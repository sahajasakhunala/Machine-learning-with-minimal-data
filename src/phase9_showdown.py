"""Phase 9: Cross-Phase Showdown Table, Master Learning Curve, & Final Markdown Report."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import (
    DEFAULT_SEEDS,
    FIGURES_DIR,
    N_LADDER,
    NUM_CLASSES,
    RESULTS_CSV,
    RESULTS_DIR,
    TRAIN_POOL_SIZE,
)

# (technique, display_name, protocol, matched_ref, batch_json_name)
SHOWDOWN_SPECS: List[Tuple[str, str, str, str, Optional[str]]] = [
    ("phase2_baseline", "Phase 2: Scratch Baseline", "32x32 SmallCNN, 2500 steps", "— (Anchor)", None),
    ("phase3_wd_dropout", "Phase 3: Regularized (WD+DO)", "32x32 SmallCNN, 2500 steps", "phase2_baseline", "batch3_paired_analysis.json"),
    ("phase4_aug_light", "Phase 4a: Light Aug (Crop+Flip)", "32x32 SmallCNN, 2500 steps", "phase2_baseline", "batch3_paired_analysis.json"),
    ("phase4_aug_strong", "Phase 4b: Strong Aug (+Jitter+Cutout)", "32x32 SmallCNN, 2500 steps", "phase2_baseline", "batch3_paired_analysis.json"),
    ("phase5_linear_probe", "Phase 5a: ResNet-18 Linear Probe", "224x224 frozen ResNet-18, 2500 steps", "phase2_baseline (recipe)", "batch4_paired_analysis.json"),
    ("phase5_finetune", "Phase 5b: ResNet-18 Fine-Tune", "128x128 ResNet-18, 2500 steps", "phase2_baseline (recipe)", "batch4_paired_analysis.json"),
    ("phase6_ssl_probe", "Phase 6a: RotNet Frozen Probe", "32x32, 2840 pretext + 2500 steps (1 enc seed)", "phase2_baseline", "batch5_paired_analysis.json"),
    ("phase6_ssl_finetune", "Phase 6b: RotNet Fine-Tune", "32x32, 2840 pretext + 2500 steps (1 enc seed)", "phase2_baseline", "batch5_paired_analysis.json"),
    ("phase7_pseudo_label", "Phase 7a: 3-Round Pseudo-Label", "32x32 SmallCNN, 2500 steps (834+833+833)", "phase2_baseline", "batch6_paired_analysis.json"),
    ("phase7_fixmatch", "Phase 7b: FixMatch (conf>=0.90)", "32x32 SmallCNN + Strong Aug, 2500 steps", "phase4_aug_strong", "batch6_paired_analysis.json"),
    ("phase8_protonet_frozen", "Phase 8a: Frozen ProtoNet", "224x224 frozen ResNet-18, 0 steps", "phase5_linear_probe", "batch7_paired_analysis.json"),
    ("phase8_knn_cosine", "Phase 8b: Frozen Cosine k-NN", "224x224 frozen ResNet-18, 0 steps", "phase5_linear_probe", "batch7_paired_analysis.json"),
]


def _lookup_paired_row(batch_file: Optional[str], tech: str, ref: str, n_key: str) -> Optional[dict]:
    if not batch_file:
        return None
    path = RESULTS_DIR / batch_file
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    ref_clean = ref.replace(" (recipe)", "")
    comp_key = f"{tech}__vs__{ref_clean}"
    comps = data.get("comparisons", {})
    if comp_key in comps:
        entry = comps[comp_key]
        rungs = entry if isinstance(entry, list) else entry.get("rungs", [])
        for r in rungs:
            if str(r["n"]) == str(n_key):
                return r
    return None


def build_showdown_table(df: pd.DataFrame, threshold: float) -> List[dict]:
    rows: List[dict] = []
    for tech, label, protocol, ref, batch_file in SHOWDOWN_SPECS:
        sub = df[df["technique"] == tech]
        if sub.empty:
            continue
        crossing_n = None
        crossing_mean = None
        crossing_std = None
        for nk in N_LADDER:
            s = sub[sub["n"].astype(str) == str(nk)]
            if s.empty:
                continue
            m = float(s["test_accuracy"].mean())
            sd = float(s["test_accuracy"].std(ddof=1))
            if m >= threshold:
                crossing_n = str(nk)
                crossing_mean = m
                crossing_std = sd
                break

        paired = _lookup_paired_row(batch_file, tech, ref, crossing_n) if crossing_n else None
        if paired:
            ci_lo, ci_hi = paired["ci_95"]
            diff_str = f"{paired['mean_diff']*100:+.2f} pts [{ci_lo*100:+.2f}, {ci_hi*100:+.2f}]"
            verdict = paired.get("verdict_holm") or paired.get("verdict") or "unadjusted"
        else:
            diff_str = "—"
            verdict = "Anchor (0.90 x full)" if tech == "phase2_baseline" else "—"

        rows.append(
            {
                "technique": tech,
                "label": label,
                "protocol": protocol,
                "min_n_mean_crossing": crossing_n or "Not reached",
                "mean_acc_at_crossing": round(crossing_mean * 100, 2) if crossing_mean is not None else None,
                "std_acc_at_crossing": round(crossing_std * 100, 2) if crossing_std is not None else None,
                "matched_reference": ref,
                "paired_diff_ci95": diff_str,
                "within_phase_holm_verdict": verdict,
            }
        )
    return rows


def plot_master_showdown(df: pd.DataFrame, threshold: float) -> None:
    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    highlights = [
        ("phase2_baseline", "Phase 2: Scratch Baseline", "--", "#444444"),
        ("phase4_aug_strong", "Phase 4b: Strong Aug", "-.", "#ff7f0e"),
        ("phase5_linear_probe", "Phase 5a: ResNet-18 Probe", "-", "#2ca02c"),
        ("phase5_finetune", "Phase 5b: ResNet-18 Fine-Tune", "-", "#1b7837"),
        ("phase6_ssl_finetune", "Phase 6b: RotNet Fine-Tune", ":", "#9467bd"),
        ("phase7_fixmatch", "Phase 7b: FixMatch", "-", "#8c564b"),
        ("phase8_protonet_frozen", "Phase 8a: Frozen ProtoNet (0 steps)", "-", "#1f77b4"),
    ]
    for tech, label, ls, color in highlights:
        sub = df[df["technique"] == tech]
        if sub.empty:
            continue
        xs, means = [], []
        for nk in N_LADDER:
            s = sub[sub["n"].astype(str) == str(nk)]
            if s.empty:
                continue
            xs.append(TRAIN_POOL_SIZE if nk == "full" else int(nk))
            means.append(s["test_accuracy"].mean() * 100.0)
        ax.plot(xs, means, linestyle=ls, marker="o", markersize=4, linewidth=2, color=color, label=label)

    ax.axhline(threshold * 100.0, color="black", linestyle=":", linewidth=1.6, label=f"Locked Threshold ({threshold*100:.2f}%)")
    ax.axvline(NUM_CLASSES, color="gray", linestyle="--", alpha=0.45, label=f"n = C ({NUM_CLASSES} classes)")
    ax.set_xscale("log")
    ax.set_xlabel("Labeled Training Samples (n, log scale)")
    ax.set_ylabel("Test Accuracy (%)")
    ax.set_title("Phase 9: Small-Data Learning Curves Across All Techniques (CIFAR-10 5-Class)")
    ax.grid(True, which="both", linestyle="--", alpha=0.3)
    ax.legend(loc="lower right", fontsize=8.5)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    out_fig = FIGURES_DIR / "phase9_master_showdown.png"
    fig.tight_layout()
    fig.savefig(out_fig, dpi=180)
    plt.close(fig)
    print(f"Saved {out_fig}")


def main() -> None:
    df = pd.read_csv(RESULTS_CSV)
    thresh_info = json.loads((RESULTS_DIR / "reliability_threshold.json").read_text(encoding="utf-8"))
    threshold = float(thresh_info["reliability_threshold_accuracy"])

    table = build_showdown_table(df, threshold)
    summary = {
        "locked_threshold_accuracy": threshold,
        "cross_phase_holm_policy": (
            "Minimum-n threshold crossings are descriptive across phases (not cross-phase Holm-corrected); "
            "each row's paired contrast against its matched reference uses its within-phase Holm-corrected df=4 interval."
        ),
        "n_lt_C_note": f"Rungs n=1 and n=2 are below C={NUM_CLASSES} classes (ceiling-limited).",
        "showdown_table": table,
    }
    (RESULTS_DIR / "phase9_showdown.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    md_lines = [
        "# Phase 9: Final Showdown Report",
        "",
        f"- **Locked Reliability Threshold**: `{threshold*100:.2f}%` (`0.90 × Phase 2 baseline full-data mean {thresh_info['full_data_test_accuracy_mean']*100:.2f}%`).",
        "- **Cross-Phase Holm Policy**: Minimum-`n` crossings are **descriptive** across phases (not cross-phase Holm-corrected). Paired differences and verdicts beside each crossing come from each phase's own within-phase Holm-corrected `df=4` analysis.",
        f"- **`n < C` Note**: Rungs `n=1` and `n=2` are below `C={NUM_CLASSES}` classes and are ceiling-limited.",
        "",
        "| Technique | Protocol | Min `n` (Mean >= 64.93%) | Mean ± Std | Matched Reference | Paired Diff & 95% CI (`df=4`) | Within-Phase Holm Verdict |",
        "|---|---|---:|---:|---|---|---|",
    ]
    for r in table:
        acc_str = f"{r['mean_acc_at_crossing']:.2f}% ± {r['std_acc_at_crossing']:.2f}%" if r["mean_acc_at_crossing"] is not None else "—"
        md_lines.append(
            f"| {r['label']} | {r['protocol']} | {r['min_n_mean_crossing']} | {acc_str} | "
            f"{r['matched_reference']} | {r['paired_diff_ci95']} | {r['within_phase_holm_verdict']} |"
        )

    (RESULTS_DIR / "phase9_report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    plot_master_showdown(df, threshold)
    print("Saved results/phase9_showdown.json and results/phase9_report.md")


if __name__ == "__main__":
    main()
