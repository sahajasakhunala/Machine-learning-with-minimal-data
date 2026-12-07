"""Tests for Phase 0 data ladder and Phase 1 overfit/underfit reference outputs."""

from __future__ import annotations

from collections import Counter

import pandas as pd

from src.config import DEFAULT_SEEDS, FIGURES_DIR, N_LADDER, NUM_CLASSES, RESULTS_DIR, TEST_SIZE, TRAIN_POOL_SIZE, UNLABELED_SIZE, VAL_SIZE
from src.data_pipeline import (
    build_and_save_splits,
    get_eval_datasets,
    get_subset,
    get_subset_indices,
    get_unlabeled_dataset,
)


def test_splits_disjoint_and_balanced():
    bundle = build_and_save_splits()
    assert len(bundle.test_idx) == TEST_SIZE
    assert len(bundle.val_idx) == VAL_SIZE
    assert len(bundle.unlabeled_idx) == UNLABELED_SIZE
    assert len(bundle.train_pool_idx) == TRAIN_POOL_SIZE

    all_idx = (
        set(bundle.test_idx.tolist())
        | set(bundle.val_idx.tolist())
        | set(bundle.unlabeled_idx.tolist())
        | set(bundle.train_pool_idx.tolist())
    )
    assert len(all_idx) == TEST_SIZE + VAL_SIZE + UNLABELED_SIZE + TRAIN_POOL_SIZE

    for split_name, idx in [
        ("test", bundle.test_idx),
        ("val", bundle.val_idx),
        ("unlabeled", bundle.unlabeled_idx),
        ("train_pool", bundle.train_pool_idx),
    ]:
        counts = Counter(int(bundle.labels[i]) for i in idx)
        assert len(counts) == NUM_CLASSES, f"{split_name} missing classes"
        assert len(set(counts.values())) == 1, f"{split_name} not balanced: {counts}"


def test_get_subset_reproducible_nested_and_stratified():
    bundle = build_and_save_splits()

    for seed in DEFAULT_SEEDS:
        prev = set()
        for rung in N_LADDER:
            idx1 = get_subset_indices(bundle, n=rung, seed=seed)
            idx2 = get_subset_indices(bundle, n=rung, seed=seed)
            assert idx1.tolist() == idx2.tolist()

            expected_len = TRAIN_POOL_SIZE if rung == "full" else int(rung)
            assert len(idx1) == expected_len
            assert prev.issubset(set(idx1.tolist()))
            prev = set(idx1.tolist())

            counts = Counter(int(bundle.labels[i]) for i in idx1)
            if expected_len >= NUM_CLASSES:
                assert len(counts) == NUM_CLASSES
                assert max(counts.values()) - min(counts.values()) <= 1
            else:
                assert len(counts) == expected_len

    # Different seeds produce distinct subsets
    s0 = get_subset_indices(bundle, n=20, seed=0)
    s1 = get_subset_indices(bundle, n=20, seed=1)
    assert s0.tolist() != s1.tolist()


def test_datasets_and_hidden_unlabeled_labels():
    bundle = build_and_save_splits()
    val_ds, test_ds = get_eval_datasets(bundle=bundle)
    unlabeled_ds = get_unlabeled_dataset(bundle=bundle)
    sub_ds = get_subset(20, seed=0, bundle=bundle)

    assert len(val_ds) == VAL_SIZE
    assert len(test_ds) == TEST_SIZE
    assert len(unlabeled_ds) == UNLABELED_SIZE
    assert len(sub_ds) == 20

    img, lbl = unlabeled_ds[0]
    assert img.shape == (3, 32, 32)
    assert lbl == -1
    _, sub_lbl = sub_ds[0]
    assert 0 <= sub_lbl < NUM_CLASSES


def test_shared_train_pool_normalization_across_all_splits():
    bundle = build_and_save_splits()
    val_ds, test_ds = get_eval_datasets(bundle=bundle)
    unlabeled_ds = get_unlabeled_dataset(bundle=bundle)
    sub_ds = get_subset(20, seed=0, bundle=bundle)

    for ds in (sub_ds, val_ds, test_ds, unlabeled_ds):
        norm = ds.transform.transforms[-1]
        assert tuple(norm.mean) == bundle.channel_mean
        assert tuple(norm.std) == bundle.channel_std


def test_phase1_outputs_and_regimes():
    csv_path = RESULTS_DIR / "phase1_curves.csv"
    fig_path = FIGURES_DIR / "phase1_overfit_underfit_goodfit.png"
    assert csv_path.exists()
    assert fig_path.exists()

    df = pd.read_csv(csv_path)
    final_by_regime = df.sort_values("epoch").groupby("regime").tail(1).set_index("regime")
    assert set(final_by_regime.index) == {"overfit", "underfit", "good_fit"}

    # Overfit memorizes tiny n=20 while validation loss climbs sharply
    assert final_by_regime.loc["overfit", "train_loss"] < 0.05
    assert final_by_regime.loc["overfit", "val_loss"] > 5.0

    # Underfit leaves both train and val loss high (> 1.1)
    assert final_by_regime.loc["underfit", "train_loss"] > 1.1
    assert final_by_regime.loc["underfit", "val_loss"] > 1.1

    # Good fit beats underfit on both train & val loss, and beats overfit on val loss
    assert final_by_regime.loc["good_fit", "train_loss"] < final_by_regime.loc["underfit", "train_loss"]
    assert final_by_regime.loc["good_fit", "val_loss"] < final_by_regime.loc["underfit", "val_loss"]
    assert final_by_regime.loc["good_fit", "val_loss"] < final_by_regime.loc["overfit", "val_loss"]

