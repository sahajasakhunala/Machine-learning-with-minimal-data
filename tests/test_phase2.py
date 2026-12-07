"""Tests for Phase 2 baseline learning curve, shared CSV logging, and locked threshold."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from src.config import DEFAULT_SEEDS, FIGURES_DIR, N_LADDER, RELIABILITY_FRACTION, RESULTS_CSV, RESULTS_DIR
from src.phase2_baseline import run_phase2


def test_phase2_csv_and_threshold_locked():
    assert RESULTS_CSV.exists(), "Shared results/experiment_results.csv missing"
    thresh_path = RESULTS_DIR / "reliability_threshold.json"
    summary_path = RESULTS_DIR / "phase2_summary.json"
    fig_path = FIGURES_DIR / "phase2_baseline_curve.png"
    assert thresh_path.exists()
    assert summary_path.exists()
    assert fig_path.exists()

    df = pd.read_csv(RESULTS_CSV)
    p2 = df[df["technique"] == "phase2_baseline"]
    expected_rows = len(N_LADDER) * len(DEFAULT_SEEDS)
    assert len(p2) == expected_rows, f"Expected {expected_rows} rows, found {len(p2)}"

    required_cols = {"technique", "n", "n_numeric", "seed", "steps", "test_accuracy", "macro_f1", "val_accuracy", "train_time_sec", "notes"}
    assert required_cols.issubset(set(df.columns))
    assert p2["steps"].nunique() == 1
    assert int(p2["steps"].iloc[0]) == 2500

    # Check threshold matches 0.90 * mean(full test_accuracy)
    thresh = json.loads(thresh_path.read_text(encoding="utf-8"))
    full_mean = float(p2[p2["n"] == "full"]["test_accuracy"].mean())
    assert abs(thresh["full_data_test_accuracy_mean"] - full_mean) < 1e-9
    assert abs(thresh["reliability_threshold_accuracy"] - RELIABILITY_FRACTION * full_mean) < 1e-9

    # Sanity check learning curve shape: full beats n=5, n=1 is exact 0.20 (balanced test set check), n=2 <= 0.45
    means = p2.groupby("n")["test_accuracy"].mean()
    assert means["full"] > means["5"] + 0.25
    assert (p2[p2["n"] == "1"]["test_accuracy"] - 0.20).abs().max() < 1e-9
    assert means["2"] <= 0.45


def test_threshold_write_once_protection():
    with pytest.raises(FileExistsError):
        run_phase2(overwrite_threshold=False)
