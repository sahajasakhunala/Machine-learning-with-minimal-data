"""Tests for Phase 5 (ResNet-18 linear probe & fine-tuning)."""

from __future__ import annotations

import json

import pandas as pd

from src.config import DEFAULT_SEEDS, FIGURES_DIR, N_LADDER, RESULTS_CSV, RESULTS_DIR


def test_phase5_outputs_and_protocol():
    assert RESULTS_CSV.exists()
    df = pd.read_csv(RESULTS_CSV)
    expected_rows = len(N_LADDER) * len(DEFAULT_SEEDS)

    for tech in ("phase5_linear_probe", "phase5_finetune"):
        sub = df[df["technique"] == tech]
        assert len(sub) == expected_rows, f"{tech}: expected {expected_rows} rows, got {len(sub)}"
        assert (sub["steps"] == 2500).all()
        notes = sub["notes"].astype(str)
        assert notes.str.contains("ckpt=final_step").all()
        assert notes.str.contains("res=128").all()
        assert notes.str.contains("no_aug").all()
        assert (sub[sub["n"] == "1"]["test_accuracy"] - 0.20).abs().max() < 1e-9

    p5_summary = json.loads((RESULTS_DIR / "phase5_summary.json").read_text(encoding="utf-8"))
    assert set(p5_summary["variants"].keys()) == {"phase5_linear_probe", "phase5_finetune"}
    assert (RESULTS_DIR / "batch4_paired_analysis.json").exists()
    assert (FIGURES_DIR / "phase5_transfer_curve.png").exists()
