"""Statistical analysis for Phase 8 (Few-Shot): protocol checks & Holm-corrected (m=20) df=4 intervals."""

from __future__ import annotations

import json

import pandas as pd

from src.analyze_batch3 import compute_splits_sha256, paired_comparison
from src.analyze_batch5 import apply_holm_family
from src.config import DEFAULT_SEEDS, N_LADDER, RESULTS_CSV, RESULTS_DIR


def assert_phase8_protocol_matched(df: pd.DataFrame) -> None:
    expected_rows = len(N_LADDER) * len(DEFAULT_SEEDS)

    for tech in ("phase8_protonet_frozen", "phase8_knn_cosine"):
        sub = df[df["technique"] == tech]
        if len(sub) != expected_rows:
            raise AssertionError(f"{tech}: expected {expected_rows} rows, found {len(sub)}")
        if not (sub["steps"] == 0).all():
            raise AssertionError(f"{tech}: expected steps == 0 for non-parametric Phase 8 arm")
        if not sub["notes"].astype(str).str.contains("ckpt=non_parametric").all():
            raise AssertionError(f"{tech}: missing ckpt=non_parametric in notes")

    probe = df[df["technique"] == "phase5_linear_probe"]
    if len(probe) != expected_rows or not (probe["steps"] == 2500).all():
        raise AssertionError("phase5_linear_probe must have 50 rows with steps == 2500")


def main() -> None:
    df = pd.read_csv(RESULTS_CSV)
    assert_phase8_protocol_matched(df)
    splits_sha = compute_splits_sha256()
    print("Phase 8 protocol check PASSED (non-parametric steps=0 vs. phase5_linear_probe steps=2500 on identical frozen ResNet-18 features).")
    print(f"Splits SHA-256: {splits_sha}")

    holm_pairs = [
        ("phase8_protonet_frozen", "phase5_linear_probe", "Parametric vs. non-parametric on identical frozen ResNet-18 features (ProtoNet 0 steps vs. Probe 2500 SGD steps)"),
        ("phase8_knn_cosine", "phase5_linear_probe", "Parametric vs. non-parametric on identical frozen ResNet-18 features (Cosine k-NN 0 steps vs. Probe 2500 SGD steps)"),
    ]
    descriptive_pairs = [
        ("phase8_protonet_frozen", "phase2_baseline", "Descriptive recipe-level reference (outside 20-test Holm family; 224x224 frozen ResNet-18 vs. 32x32 scratch SmallCNN)"),
    ]

    report = {
        "splits_sha256": splits_sha,
        "holm_family": "2_contrasts_x_10_rungs (20 tests)",
        "protocol_exception_note": (
            "Non-parametric methods (steps=0, ckpt=non_parametric) are compared to parametric phase5_linear_probe "
            "(steps=2500) on identical cached frozen 224x224 ResNet-18 features, not on step budget."
        ),
        "comparisons": {},
        "descriptive_references": {},
    }

    prepared = [(a, b, desc, paired_comparison(df, a, b)) for a, b, desc in holm_pairs]
    apply_holm_family([(a, b, res) for a, b, _, res in prepared], df)

    for a, b, desc, res in prepared:
        report["comparisons"][f"{a}__vs__{b}"] = {"description": desc, "rungs": res}
        print(f"\n=== Paired Intervals (df=4, Holm m=20): {a} - {b} ({desc}) ===")
        for row in res:
            print(
                f"  n={row['n']:>4}: diff={row['mean_diff']:+.4f} ± {row['std_diff']:.4f} "
                f"CI95={row['ci_95']} p_holm={row['p_holm']:.4f} -> {row['verdict_holm']}"
            )

    for a, b, desc in descriptive_pairs:
        res = paired_comparison(df, a, b)
        report["descriptive_references"][f"{a}__vs__{b}"] = {"description": desc, "rungs": res}

    out_path = RESULTS_DIR / "batch7_paired_analysis.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
