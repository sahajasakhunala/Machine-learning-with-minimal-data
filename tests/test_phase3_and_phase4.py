"""Tests for Phase 3 (regularization) and Phase 4 (light vs strong augmentation)."""

from __future__ import annotations

import json

import pandas as pd

from src.config import DEFAULT_SEEDS, FIGURES_DIR, N_LADDER, RESULTS_CSV, RESULTS_DIR


def test_phase3_and_phase4_outputs():
    assert RESULTS_CSV.exists()
    df = pd.read_csv(RESULTS_CSV)
    expected_rows = len(N_LADDER) * len(DEFAULT_SEEDS)

    for tech in ("phase3_regularization", "phase4_aug_light", "phase4_aug_strong"):
        sub = df[df["technique"] == tech]
        assert len(sub) == expected_rows, f"{tech}: expected {expected_rows} rows, got {len(sub)}"
        assert (sub["steps"] >= 100).all() and (sub["steps"] <= 2500).all()
        # Balanced test set sanity check: n=1 lands at 0.2000 for non-mixup, and close to 0.20 for mixup
        if tech != "phase4_aug_strong":
            assert (sub[sub["n"] == "1"]["test_accuracy"] - 0.20).abs().max() < 1e-9

    p3_summary = json.loads((RESULTS_DIR / "phase3_summary.json").read_text(encoding="utf-8"))
    p4_summary = json.loads((RESULTS_DIR / "phase4_summary.json").read_text(encoding="utf-8"))
    assert len(p3_summary["rungs"]) == len(N_LADDER)
    assert set(p4_summary["variants"].keys()) == {"phase4_aug_light", "phase4_aug_strong"}

    assert (FIGURES_DIR / "phase3_regularization_curve.png").exists()
    assert (FIGURES_DIR / "phase4_augmentation_curve.png").exists()
