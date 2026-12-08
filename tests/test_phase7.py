"""Tests for Phase 7 (Semi-Supervised disjointness, pseudo-label diagnostic, and FixMatch)."""

from __future__ import annotations

import json

import pandas as pd

from src.config import DEFAULT_SEEDS, FIGURES_DIR, N_LADDER, RESULTS_CSV, RESULTS_DIR
from src.data_pipeline import build_and_save_splits, make_normalized_tensor_dataset


def test_phase7_unlabeled_disjoint_and_hidden():
    bundle = build_and_save_splits()
    unlabeled = set(bundle.unlabeled_idx.tolist())
    labeled_all = (
        set(bundle.train_pool_idx.tolist())
        | set(bundle.val_idx.tolist())
        | set(bundle.test_idx.tolist())
    )
    assert len(unlabeled) == 10000
    assert unlabeled.isdisjoint(labeled_all), "Unlabeled pool overlaps labeled splits!"
    unlab_ds = make_normalized_tensor_dataset(bundle, bundle.unlabeled_idx, hide_labels=True)
    assert (unlab_ds.tensors[1] == -1).all(), "Unlabeled tensor dataset leaked ground-truth labels!"

    from torch.utils.data import DataLoader
    loader = DataLoader(unlab_ds, batch_size=256, shuffle=False)
    for _, yb in loader:
        assert (yb == -1).all(), "Training batch loaded non-hidden labels from unlabeled pool!"


def test_phase7_outputs_and_protocol():
    assert RESULTS_CSV.exists()
    df = pd.read_csv(RESULTS_CSV)
    expected_rows = len(N_LADDER) * len(DEFAULT_SEEDS)

    for tech in ("phase7_pseudo_label", "phase7_fixmatch"):
        sub = df[df["technique"] == tech]
        assert len(sub) == expected_rows, f"{tech}: expected {expected_rows} rows, got {len(sub)}"
        assert (sub["steps"] == 2500).all()
        assert sub["notes"].astype(str).str.contains("ckpt=final_step").all()
        if tech == "phase7_pseudo_label":
            assert (sub[sub["n"] == "1"]["test_accuracy"] - 0.20).abs().max() < 1e-9

    diag = json.loads((RESULTS_DIR / "phase7_pseudo_diagnostic.json").read_text(encoding="utf-8"))
    assert len(diag["summary_by_rung"]) == len(N_LADDER)
    assert (RESULTS_DIR / "phase7_summary.json").exists()
    assert (RESULTS_DIR / "batch6_paired_analysis.json").exists()
    assert (FIGURES_DIR / "phase7_semi_supervised_curve.png").exists()
    assert (FIGURES_DIR / "phase7_pseudo_diagnostic.png").exists()
