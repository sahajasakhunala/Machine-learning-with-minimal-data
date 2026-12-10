"""Tests for Phase 8 (Few-Shot Learning: ProtoNet & Cosine k-NN)."""

from __future__ import annotations

import json

import pandas as pd

from src.config import DEFAULT_SEEDS, FIGURES_DIR, N_LADDER, RESULTS_CSV, RESULTS_DIR


def test_phase8_outputs_and_protocol():
    assert RESULTS_CSV.exists()
    df = pd.read_csv(RESULTS_CSV)
    expected_rows = len(N_LADDER) * len(DEFAULT_SEEDS)

    for tech in ("phase8_protonet_frozen", "phase8_knn_cosine"):
        sub = df[df["technique"] == tech]
        assert len(sub) == expected_rows, f"{tech}: expected {expected_rows} rows, got {len(sub)}"
        assert (sub["steps"] == 0).all()
        assert sub["notes"].astype(str).str.contains("ckpt=non_parametric").all()
        assert (sub[sub["n"] == "1"]["test_accuracy"] - 0.20).abs().max() < 1e-9

    assert (RESULTS_DIR / "phase8_resnet18_features.pt").exists()
    assert (RESULTS_DIR / "phase8_summary.json").exists()
    assert (RESULTS_DIR / "batch7_paired_analysis.json").exists()
    assert (FIGURES_DIR / "phase8_few_shot_curve.png").exists()
