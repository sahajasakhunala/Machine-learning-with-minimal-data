"""Phase 0 entry point: build and verify the data ladder, frozen test set, and unlabeled pool."""

from __future__ import annotations

import json
from collections import Counter
from typing import Dict

from src.config import CLASS_NAMES, DEFAULT_SEEDS, N_LADDER, RESULTS_DIR, SPLITS_FILE
from src.data_pipeline import (
    SplitBundle,
    build_and_save_splits,
    get_eval_datasets,
    get_subset_indices,
    get_unlabeled_dataset,
)


def _class_counts(labels, indices) -> Dict[str, int]:
    counts = Counter(int(labels[i]) for i in indices)
    return {CLASS_NAMES[c]: counts.get(c, 0) for c in range(len(CLASS_NAMES))}


def verify_phase0(bundle: SplitBundle) -> dict:
    """Verify disjoint splits, strict nesting across the n-ladder, and hidden unlabeled labels."""
    sets = {
        "test": set(bundle.test_idx.tolist()),
        "val": set(bundle.val_idx.tolist()),
        "unlabeled": set(bundle.unlabeled_idx.tolist()),
        "train_pool": set(bundle.train_pool_idx.tolist()),
    }
    names = list(sets.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            overlap = sets[names[i]] & sets[names[j]]
            if overlap:
                raise AssertionError(f"Overlap between {names[i]} and {names[j]}: {len(overlap)} items")

    val_ds, test_ds = get_eval_datasets(bundle=bundle)
    unlabeled_ds = get_unlabeled_dataset(bundle=bundle)
    if len(unlabeled_ds) > 0 and unlabeled_ds[0][1] != -1:
        raise AssertionError("Unlabeled pool leaked a ground-truth label!")

    ladder_report = {}
    for seed in DEFAULT_SEEDS:
        prev_set: set[int] = set()
        seed_rungs = {}
        for rung in N_LADDER:
            idx = get_subset_indices(bundle, n=rung, seed=seed)
            cur_set = set(idx.tolist())
            if not prev_set.issubset(cur_set):
                raise AssertionError(f"Nesting violated at seed={seed}, n={rung}")
            prev_set = cur_set
            seed_rungs[str(rung)] = {
                "size": len(idx),
                "class_counts": _class_counts(bundle.labels, idx),
            }
        ladder_report[str(seed)] = seed_rungs

    return {
        "splits_file": str(SPLITS_FILE),
        "total_images": int(len(bundle.images)),
        "split_sizes": {k: len(v) for k, v in sets.items()},
        "split_class_counts": {
            "test": _class_counts(bundle.labels, bundle.test_idx),
            "val": _class_counts(bundle.labels, bundle.val_idx),
            "unlabeled": _class_counts(bundle.labels, bundle.unlabeled_idx),
            "train_pool": _class_counts(bundle.labels, bundle.train_pool_idx),
        },
        "eval_dataset_lengths": {"val": len(val_ds), "test": len(test_ds), "unlabeled": len(unlabeled_ds)},
        "channel_mean": list(bundle.channel_mean),
        "channel_std": list(bundle.channel_std),
        "notes": {
            "normalization": "Channel mean and std are computed solely from train_pool and shared identically across train_pool, val, test, and unlabeled.",
            "tiny_rungs": "With 5 classes, n=1 (1 class) and n=2 (2 classes) cannot cover all 5 classes; they measure missing-class collapse (accuracy ceilings 20% and 40%) rather than full 5-class discrimination.",
        },
        "ladder_seed0": ladder_report["0"],
    }


def main() -> None:
    bundle = build_and_save_splits()
    summary = verify_phase0(bundle)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "phase0_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Phase 0 complete. Splits saved to {SPLITS_FILE}")
    print(f"Summary saved to {out_path}")
    print(f"Split sizes: {summary['split_sizes']}")
    print("Seed 0 ladder counts:")
    for rung, info in summary["ladder_seed0"].items():
        print(f"  n={rung:>4}: size={info['size']:>5} | {info['class_counts']}")


if __name__ == "__main__":
    main()
