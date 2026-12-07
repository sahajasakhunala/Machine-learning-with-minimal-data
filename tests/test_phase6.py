"""Tests for Phase 6 (Self-Supervised RotNet disjointness, probe & fine-tuning)."""

from __future__ import annotations

import json

import pandas as pd
import torch

from src.config import DEFAULT_SEEDS, FIGURES_DIR, N_LADDER, RESULTS_CSV, RESULTS_DIR
from src.data_pipeline import build_and_save_splits


def test_phase6_pretraining_indices_disjoint_from_labeled_splits():
    bundle = build_and_save_splits()
    unlabeled = set(bundle.unlabeled_idx.tolist())
    labeled_all = (
        set(bundle.train_pool_idx.tolist())
        | set(bundle.val_idx.tolist())
        | set(bundle.test_idx.tolist())
    )
    assert len(unlabeled) == 10000
    assert unlabeled.isdisjoint(labeled_all), "Unlabeled pretraining pool overlaps labeled splits!"

    # Also verify the 9,000 / 1,000 pretext train/val split stays strictly inside unlabeled_idx and disjoint
    perm = torch.randperm(len(bundle.unlabeled_idx), generator=torch.Generator().manual_seed(42)).numpy()
    pre_train = set(bundle.unlabeled_idx[perm[:9000]].tolist())
    pre_val = set(bundle.unlabeled_idx[perm[9000:]].tolist())
    assert len(pre_train) == 9000 and len(pre_val) == 1000
    assert pre_train.isdisjoint(pre_val)
    assert pre_train.isdisjoint(labeled_all) and pre_val.isdisjoint(labeled_all)


def test_phase6_outputs_and_protocol():
    assert RESULTS_CSV.exists()
    df = pd.read_csv(RESULTS_CSV)
    expected_rows = len(N_LADDER) * len(DEFAULT_SEEDS)

    for tech in ("phase6_ssl_probe", "phase6_ssl_finetune"):
        sub = df[df["technique"] == tech]
        assert len(sub) == expected_rows, f"{tech}: expected {expected_rows} rows, got {len(sub)}"
        assert (sub["steps"] == 2500).all()
        notes = sub["notes"].astype(str)
        assert notes.str.contains("ckpt=final_step").all()
        assert (sub[sub["n"] == "1"]["test_accuracy"] - 0.20).abs().max() < 1e-9

    p6_summary = json.loads((RESULTS_DIR / "phase6_summary.json").read_text(encoding="utf-8"))
    assert set(p6_summary["variants"].keys()) == {"phase6_ssl_probe", "phase6_ssl_finetune"}
    assert "pretext_info" in p6_summary
    assert "compute_budget_note" in p6_summary
    assert (RESULTS_DIR / "batch5_paired_analysis.json").exists()
    assert (FIGURES_DIR / "phase6_ssl_curve.png").exists()
