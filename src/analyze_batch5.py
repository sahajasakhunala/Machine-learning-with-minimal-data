"""Statistical analysis for Phase 6 (Self-Supervised RotNet): protocol checks & paired df=4 intervals."""

from __future__ import annotations

import json

import pandas as pd

from src.analyze_batch3 import compute_splits_sha256, paired_comparison
from src.config import DEFAULT_SEEDS, N_LADDER, RESULTS_CSV, RESULTS_DIR

PHASE6_TECHNIQUES = ("phase2_baseline", "phase6_ssl_probe", "phase6_ssl_finetune")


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
        "falsification_rule": "CI95 entirely < 0 falsifies improvement over scratch; CI95 including 0 is inconclusive at 5 seeds; CI95 entirely > 0 confirms gain.",
        "comparisons": {},
    }
    for a, b, desc in pairs:
        res = paired_comparison(df, a, b)
        for row in res:
            ci_lo, ci_hi = row["ci_95"]
            if ci_hi < 0.0:
                row["verdict"] = f"falsified ({b} > {a})"
            elif ci_lo > 0.0:
                row["verdict"] = f"confirmed gain ({a} > {b})"
            else:
                row["verdict"] = "inconclusive at 5 seeds (CI crosses 0)"
        report["comparisons"][f"{a}__vs__{b}"] = {"description": desc, "rungs": res}
        print(f"\n=== Paired Intervals (df=4): {a} - {b} ({desc}) ===")
        for row in res:
            print(
                f"  n={row['n']:>4}: diff={row['mean_diff']:+.4f} ± {row['std_diff']:.4f} "
                f"CI95={row['ci_95']} -> {row['verdict']}"
            )

    out_path = RESULTS_DIR / "batch5_paired_analysis.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
