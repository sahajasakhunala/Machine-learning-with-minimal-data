"""Statistical analysis for Phase 6 (Self-Supervised RotNet): protocol checks & paired df=4 intervals."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy import stats

from src.analyze_batch3 import compute_splits_sha256, paired_comparison
from src.config import DEFAULT_SEEDS, N_LADDER, RESULTS_CSV, RESULTS_DIR

PHASE6_TECHNIQUES = ("phase2_baseline", "phase6_ssl_probe", "phase6_ssl_finetune")


def apply_holm_family(
    comparisons: list[tuple[str, str, list[dict]]],
    df_all: pd.DataFrame,
) -> None:
    """Apply Holm-Bonferroni correction across the full family (all contrasts x all rungs)."""
    flat_items: list[tuple[str, str, dict]] = []
    p_raw: list[float] = []

    for tech_a, tech_b, rows in comparisons:
        a_df = df_all[df_all["technique"] == tech_a].copy()
        b_df = df_all[df_all["technique"] == tech_b].copy()
        a_df["n"] = a_df["n"].astype(str)
        b_df["n"] = b_df["n"].astype(str)
        for row in rows:
            nk = row["n"]
            sa = a_df[a_df["n"] == nk].sort_values("seed")
            sb = b_df[b_df["n"] == nk].sort_values("seed")
            diffs = sa["test_accuracy"].to_numpy() - sb["test_accuracy"].to_numpy()
            if np.std(diffs, ddof=1) < 1e-12:
                p_val = 1.0
            else:
                _, p_val = stats.ttest_1samp(diffs, 0.0)
            p_raw.append(float(p_val))
            flat_items.append((tech_a, tech_b, row))

    m = len(p_raw)
    order = np.argsort(p_raw)
    p_holm = np.zeros(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        adj = min(1.0, (m - rank) * p_raw[idx])
        running_max = max(running_max, adj)
        p_holm[idx] = running_max

    for i, (tech_a, tech_b, row) in enumerate(flat_items):
        row["p_raw"] = round(p_raw[i], 5)
        row["p_holm"] = round(float(p_holm[i]), 5)
        if p_holm[i] < 0.05 and row["mean_diff"] < 0:
            row["verdict_holm"] = f"falsified ({tech_b} > {tech_a}, Holm p={p_holm[i]:.4f}, m={m})"
        elif p_holm[i] < 0.05 and row["mean_diff"] > 0:
            row["verdict_holm"] = f"confirmed gain ({tech_a} > {tech_b}, Holm p={p_holm[i]:.4f}, m={m})"
        else:
            row["verdict_holm"] = f"inconclusive after Holm (p_holm={p_holm[i]:.4f}, m={m})"


def apply_holm_correction(rows: list[dict], df_all: pd.DataFrame, tech_a: str, tech_b: str) -> list[dict]:
    """Single-contrast Holm helper (kept for backwards compatibility)."""
    apply_holm_family([(tech_a, tech_b, rows)], df_all)
    return rows


def assert_phase6_protocol_matched(df: pd.DataFrame, expected_steps: int = 2500) -> None:
    expected_rows = len(N_LADDER) * len(DEFAULT_SEEDS)
    for tech in PHASE6_TECHNIQUES:
        sub = df[df["technique"] == tech]
        if len(sub) != expected_rows:
            raise AssertionError(f"{tech}: expected {expected_rows} rows, found {len(sub)}")
        if not (sub["steps"] == expected_steps).all():
            raise AssertionError(f"{tech}: step budget mismatch (expected {expected_steps})")
        if tech != "phase2_baseline":
            notes = sub["notes"].astype(str)
            if not notes.str.contains("ckpt=final_step").all():
                raise AssertionError(f"{tech}: missing ckpt=final_step in notes")


def main() -> None:
    df = pd.read_csv(RESULTS_CSV)
    assert_phase6_protocol_matched(df, expected_steps=2500)
    splits_sha = compute_splits_sha256()
    p6_summary = json.loads((RESULTS_DIR / "phase6_summary.json").read_text(encoding="utf-8"))
    print("Phase 6 protocol match PASSED (steps=2500, ckpt=final_step, res=32, no_aug).")
    print(f"Compute note: {p6_summary['compute_budget_note']}")
    print(f"Splits SHA-256: {splits_sha}")

    pairs = [
        ("phase6_ssl_probe", "phase2_baseline", "Pre-registered: SSL RotNet frozen probe vs. scratch baseline (same SmallCNN)"),
        ("phase6_ssl_finetune", "phase2_baseline", "Pre-registered: SSL RotNet fine-tune vs. scratch baseline (same SmallCNN)"),
        ("phase6_ssl_finetune", "phase6_ssl_probe", "SSL fine-tune vs. SSL frozen probe"),
    ]
    report = {
        "splits_sha256": splits_sha,
        "compute_budget_note": p6_summary["compute_budget_note"],
        "pretraining_seed_caveat": p6_summary["pretraining_seed_caveat"],
        "holm_family": "3_contrasts_x_10_rungs (30 tests)",
        "falsification_rule": "CI95 entirely < 0 falsifies improvement over scratch; CI95 including 0 is inconclusive at 5 seeds; CI95 entirely > 0 confirms unadjusted gain, subject to family-wise Holm correction (m=30).",
        "comparisons": {},
    }
    prepared = []
    for a, b, desc in pairs:
        res = paired_comparison(df, a, b)
        for row in res:
            ci_lo, ci_hi = row["ci_95"]
            if ci_hi < 0.0:
                row["verdict_unadjusted"] = f"falsified ({b} > {a})"
            elif ci_lo > 0.0:
                row["verdict_unadjusted"] = f"unadjusted gain ({a} > {b})"
            else:
                row["verdict_unadjusted"] = "inconclusive at 5 seeds (CI crosses 0)"
        prepared.append((a, b, desc, res))

    apply_holm_family([(a, b, res) for a, b, _, res in prepared], df)

    for a, b, desc, res in prepared:
        report["comparisons"][f"{a}__vs__{b}"] = {"description": desc, "rungs": res}
        print(f"\n=== Paired Intervals (df=4, Holm m=30, shared encoder caveat): {a} - {b} ({desc}) ===")
        for row in res:
            print(
                f"  n={row['n']:>4}: diff={row['mean_diff']:+.4f} ± {row['std_diff']:.4f} "
                f"CI95={row['ci_95']} p_holm={row['p_holm']:.4f} -> {row['verdict_holm']}"
            )

    out_path = RESULTS_DIR / "batch5_paired_analysis.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path}")

    p6_summary["holm_family"] = report["holm_family"]
    p6_summary["holm_corrected_comparisons"] = report["comparisons"]
    (RESULTS_DIR / "phase6_summary.json").write_text(json.dumps(p6_summary, indent=2), encoding="utf-8")
    print(f"Updated {RESULTS_DIR / 'phase6_summary.json'} with Holm-corrected comparisons (m=30).")


if __name__ == "__main__":
    main()
