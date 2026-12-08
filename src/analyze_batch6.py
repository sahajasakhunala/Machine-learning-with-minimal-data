"""Statistical analysis for Phase 7 (Semi-Supervised): protocol checks & Holm-corrected df=4 intervals."""

from __future__ import annotations

import json

import pandas as pd

from src.analyze_batch3 import compute_splits_sha256, paired_comparison
from src.analyze_batch5 import apply_holm_family
from src.config import DEFAULT_SEEDS, N_LADDER, RESULTS_CSV, RESULTS_DIR

PHASE7_TECHNIQUES = ("phase2_baseline", "phase4_aug_strong", "phase7_pseudo_label", "phase7_fixmatch")


def assert_phase7_protocol_matched(df: pd.DataFrame, expected_steps: int = 2500) -> None:
    expected_rows = len(N_LADDER) * len(DEFAULT_SEEDS)
    for tech in PHASE7_TECHNIQUES:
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
    assert_phase7_protocol_matched(df, expected_steps=2500)
    splits_sha = compute_splits_sha256()
    print("Phase 7 protocol match PASSED (steps=2500, ckpt=final_step).")
    print(f"Splits SHA-256: {splits_sha}")

    holm_pairs = [
        ("phase7_fixmatch", "phase4_aug_strong", "Primary: FixMatch vs. Strong Aug (same strong-aug family, isolates unlabeled consistency)"),
        ("phase7_pseudo_label", "phase2_baseline", "Secondary: 3-round Pseudo-Labeling vs. Scratch Baseline (same no-aug SmallCNN)"),
        ("phase7_fixmatch", "phase7_pseudo_label", "Direct SSL comparison: FixMatch vs. 3-round Pseudo-Labeling"),
    ]
    descriptive_pairs = [
        ("phase7_fixmatch", "phase2_baseline", "Descriptive recipe-level reference (outside 30-test Holm family; confounds aug + SSL)"),
    ]
    report = {
        "splits_sha256": splits_sha,
        "holm_family": "3_contrasts_x_10_rungs (30 tests)",
        "pseudo_label_small_n_note": (
            "At n=1 and n=2, round 0 trains on 1-2 examples so pseudo-labeling starts from a near-random model; "
            "report those rungs as pseudo-labeling from a near-random model rather than evidence against self-training "
            "(informative rungs begin around n>=50)."
        ),
        "comparisons": {},
        "descriptive_references": {},
    }

    prepared = [(a, b, desc, paired_comparison(df, a, b)) for a, b, desc in holm_pairs]
    apply_holm_family([(a, b, res) for a, b, _, res in prepared], df)

    for a, b, desc, res in prepared:
        report["comparisons"][f"{a}__vs__{b}"] = {"description": desc, "rungs": res}
        print(f"\n=== Paired Intervals (df=4, Holm m=30): {a} - {b} ({desc}) ===")
        for row in res:
            print(
                f"  n={row['n']:>4}: diff={row['mean_diff']:+.4f} ± {row['std_diff']:.4f} "
                f"CI95={row['ci_95']} p_holm={row['p_holm']:.4f} -> {row['verdict_holm']}"
            )

    for a, b, desc in descriptive_pairs:
        res = paired_comparison(df, a, b)
        report["descriptive_references"][f"{a}__vs__{b}"] = {"description": desc, "rungs": res}
        print(f"\n=== Descriptive Recipe Reference (unadjusted): {a} - {b} ===")
        for row in res:
            print(f"  n={row['n']:>4}: diff={row['mean_diff']:+.4f} ± {row['std_diff']:.4f} CI95={row['ci_95']}")

    out_path = RESULTS_DIR / "batch6_paired_analysis.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
