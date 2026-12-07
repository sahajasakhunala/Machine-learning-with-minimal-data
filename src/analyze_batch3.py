"""Statistical analysis for Batch 3: protocol-match assertions, split-hash check, and paired seed intervals."""

from __future__ import annotations

import hashlib
import json
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy import stats

from src.config import DEFAULT_SEEDS, N_LADDER, RESULTS_CSV, RESULTS_DIR, SPLITS_FILE

FIXED_TECHNIQUES = (
    "phase2_baseline",
    "phase3_regularization",
    "phase4_aug_light",
    "phase4_aug_strong",
)


def compute_splits_sha256() -> str:
    return hashlib.sha256(SPLITS_FILE.read_bytes()).hexdigest()


def assert_protocol_matched(df: pd.DataFrame, expected_steps: int = 2500) -> None:
    """Enforce that Phase 2 and fixed-budget Phase 3/4 rows share steps=2500 and final-step eval."""
    expected_rows = len(N_LADDER) * len(DEFAULT_SEEDS)
    for tech in FIXED_TECHNIQUES:
        sub = df[df["technique"] == tech]
        if len(sub) != expected_rows:
            raise AssertionError(f"{tech}: expected {expected_rows} rows, found {len(sub)}")
        bad_steps = sub[sub["steps"] != expected_steps]
        if not bad_steps.empty:
            raise AssertionError(
                f"{tech}: found {len(bad_steps)} rows with steps != {expected_steps} "
                f"(e.g., steps={bad_steps['steps'].unique().tolist()})"
            )
        if tech != "phase2_baseline":
            bad_ckpt = sub[~sub["notes"].astype(str).str.contains("ckpt=final_step", na=False)]
            if not bad_ckpt.empty:
                raise AssertionError(
                    f"{tech}: found {len(bad_ckpt)} rows missing 'ckpt=final_step' in notes."
                )


def paired_comparison(df: pd.DataFrame, tech_a: str, tech_b: str) -> List[Dict[str, object]]:
    """Compute paired (tech_a - tech_b) stats across matching (n, seed) runs."""
    a_df = df[df["technique"] == tech_a].copy()
    b_df = df[df["technique"] == tech_b].copy()
    a_df["n"] = a_df["n"].astype(str)
    b_df["n"] = b_df["n"].astype(str)

    results = []
    for rung in N_LADDER:
        nk = str(rung)
        sa = a_df[a_df["n"] == nk].sort_values("seed")
        sb = b_df[b_df["n"] == nk].sort_values("seed")
        merged = pd.merge(
            sa[["seed", "test_accuracy", "steps"]],
            sb[["seed", "test_accuracy", "steps"]],
            on="seed",
            suffixes=("_a", "_b"),
        )
        diffs = (merged["test_accuracy_a"] - merged["test_accuracy_b"]).to_numpy()
        mean_diff = float(diffs.mean())
        std_diff = float(diffs.std(ddof=1)) if len(diffs) > 1 else 0.0
        se = std_diff / np.sqrt(len(diffs)) if len(diffs) > 0 else 0.0
        t_crit = float(stats.t.ppf(0.975, df=len(diffs) - 1)) if len(diffs) > 1 else 0.0
        ci_low = mean_diff - t_crit * se
        ci_high = mean_diff + t_crit * se
        crosses_zero = (ci_low <= 0.0 <= ci_high) or abs(std_diff) < 1e-12
        verdict = (
            "no detectable difference (inconclusive at 5 seeds)"
            if crosses_zero
            else (f"{tech_a} > {tech_b}" if mean_diff > 0 else f"{tech_b} > {tech_a}")
        )

        heldout = merged[merged["seed"] != 0]
        heldout_diff = float((heldout["test_accuracy_a"] - heldout["test_accuracy_b"]).mean())

        results.append(
            {
                "n": nk,
                "mean_diff": round(mean_diff, 4),
                "std_diff": round(std_diff, 4),
                "ci_95": [round(ci_low, 4), round(ci_high, 4)],
                "heldout_seeds_1_4_mean_diff": round(heldout_diff, 4),
                "mean_steps_a": float(merged["steps_a"].mean()),
                "mean_steps_b": float(merged["steps_b"].mean()),
                "verdict": verdict,
            }
        )
    return results


def main() -> None:
    df = pd.read_csv(RESULTS_CSV)
    assert_protocol_matched(df, expected_steps=2500)
    splits_sha = compute_splits_sha256()
    print(f"Protocol match PASSED (all fixed-budget rows have steps=2500 & final-step eval).")
    print(f"Splits SHA-256: {splits_sha}")

    pairs = [
        ("phase3_regularization", "phase2_baseline"),
        ("phase4_aug_light", "phase3_regularization"),
        ("phase4_aug_strong", "phase4_aug_light"),
        ("phase4_aug_strong", "phase2_baseline"),
    ]
    report = {
        "splits_sha256": splits_sha,
        "protocol": "2500 fixed steps, batch=64, final-step evaluation",
        "tuning_bias_note": "Phase 3 selected per-n configs on seed 0 val_loss; heldout_seeds_1_4_mean_diff excludes seed 0.",
        "comparisons": {},
    }
    # Print paired intervals first before summarizing means
    for a, b in pairs:
        res = paired_comparison(df, a, b)
        report["comparisons"][f"{a}__vs__{b}"] = res
        print(f"\n=== Paired Intervals (df=4): {a} - {b} ===")
        for row in res:
            print(
                f"  n={row['n']:>4}: diff={row['mean_diff']:+.4f} ± {row['std_diff']:.4f} "
                f"CI95={row['ci_95']} (seeds1-4={row['heldout_seeds_1_4_mean_diff']:+.4f}) -> {row['verdict']}"
            )

    out_path = RESULTS_DIR / "batch3_paired_analysis.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
