"""Statistical analysis for Batch 4 (Phase 5): protocol enforcement, split hash, and paired df=4 intervals."""

from __future__ import annotations

import json

import pandas as pd

from src.config import DEFAULT_SEEDS, N_LADDER, RESULTS_CSV, RESULTS_DIR
from src.analyze_batch3 import compute_splits_sha256, paired_comparison

PHASE5_TECHNIQUES = ("phase2_baseline", "phase5_linear_probe", "phase5_finetune")


def assert_phase5_protocol_matched(df: pd.DataFrame, expected_steps: int = 2500) -> None:
    expected_rows = len(N_LADDER) * len(DEFAULT_SEEDS)
    for tech in PHASE5_TECHNIQUES:
        sub = df[df["technique"] == tech]
        if len(sub) != expected_rows:
            raise AssertionError(f"{tech}: expected {expected_rows} rows, found {len(sub)}")
        if not (sub["steps"] == expected_steps).all():
            raise AssertionError(f"{tech}: step budget mismatch (expected {expected_steps})")
        if tech != "phase2_baseline":
            notes = sub["notes"].astype(str)
            if not notes.str.contains("ckpt=final_step").all():
                raise AssertionError(f"{tech}: missing ckpt=final_step in notes")
            if not notes.str.contains("res=128").all() or not notes.str.contains("no_aug").all():
                raise AssertionError(f"{tech}: missing matched res=128 / no_aug in notes")


def main() -> None:
    df = pd.read_csv(RESULTS_CSV)
    assert_phase5_protocol_matched(df, expected_steps=2500)
    splits_sha = compute_splits_sha256()
    print("Phase 5 protocol match PASSED (steps=2500, ckpt=final_step, res=128, no_aug).")
    print(f"Splits SHA-256: {splits_sha}")

    pairs = [
        ("phase5_finetune", "phase5_linear_probe", "Primary isolated comparison (unfrozen vs. frozen at 128x128, no_aug)"),
        ("phase5_linear_probe", "phase2_baseline", "Combined transfer probe recipe (ResNet-18 128x128) vs. 32x32 scratch control"),
        ("phase5_finetune", "phase2_baseline", "Combined transfer fine-tune recipe (ResNet-18 128x128) vs. 32x32 scratch control"),
    ]
    report = {"splits_sha256": splits_sha, "comparisons": {}}
    for a, b, desc in pairs:
        res = paired_comparison(df, a, b)
        report["comparisons"][f"{a}__vs__{b}"] = {"description": desc, "rungs": res}
        print(f"\n=== Paired Intervals (df=4): {a} - {b} ({desc}) ===")
        for row in res:
            print(
                f"  n={row['n']:>4}: diff={row['mean_diff']:+.4f} ± {row['std_diff']:.4f} "
                f"CI95={row['ci_95']} -> {row['verdict']}"
            )

    out_path = RESULTS_DIR / "batch4_paired_analysis.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
