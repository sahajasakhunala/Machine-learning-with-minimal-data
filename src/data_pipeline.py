"""Phase 0 data pipeline: 5-class CIFAR-10 splits, unlabeled pool, and get_subset(n, seed)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple, Union

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, TensorDataset
from torchvision import datasets, transforms

from src.config import (
    CLASS_NAMES,
    NUM_CLASSES,
    RAW_DATA_DIR,
    SELECTED_CIFAR10_CLASSES,
    SPLIT_SEED,
    SPLITS_FILE,
    TEST_SIZE,
    TRAIN_POOL_SIZE,
    UNLABELED_SIZE,
    VAL_SIZE,
)

SubsetSize = Union[int, str]


@dataclass(frozen=True)
class SplitBundle:
    """Container for deterministic dataset images, remapped labels, and split indices."""

    images: np.ndarray  # shape (30000, 32, 32, 3), uint8
    labels: np.ndarray  # shape (30000,), int64 in [0, 4]
    train_pool_idx: np.ndarray
    val_idx: np.ndarray
    unlabeled_idx: np.ndarray
    test_idx: np.ndarray
    channel_mean: Tuple[float, float, float]
    channel_std: Tuple[float, float, float]


def _load_filtered_cifar10(raw_dir: Path = RAW_DATA_DIR) -> Tuple[np.ndarray, np.ndarray]:
    """Download CIFAR-10 train+test, filter to the 5 target classes, and remap labels 0..4."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    train_ds = datasets.CIFAR10(root=str(raw_dir), train=True, download=True)
    test_ds = datasets.CIFAR10(root=str(raw_dir), train=False, download=True)

    all_images = np.concatenate([train_ds.data, test_ds.data], axis=0)
    all_targets = np.array(list(train_ds.targets) + list(test_ds.targets), dtype=np.int64)

    class_map = {orig_cls: new_cls for new_cls, orig_cls in enumerate(SELECTED_CIFAR10_CLASSES)}
    keep_mask = np.isin(all_targets, SELECTED_CIFAR10_CLASSES)

    filtered_images = all_images[keep_mask]
    filtered_labels = np.array([class_map[int(y)] for y in all_targets[keep_mask]], dtype=np.int64)
    return filtered_images, filtered_labels


def _stratified_partition(
    labels: np.ndarray,
    sizes: Sequence[int],
    seed: int,
) -> List[np.ndarray]:
    """Partition indices into disjoint stratified splits matching `sizes`."""
    total = len(labels)
    if sum(sizes) != total:
        raise ValueError(f"Split sizes {sizes} sum to {sum(sizes)}, expected {total}.")
    if any(s % NUM_CLASSES != 0 for s in sizes):
        raise ValueError(f"All split sizes {sizes} must be divisible by {NUM_CLASSES} classes.")

    rng = np.random.default_rng(seed)
    per_class_buckets: List[List[int]] = [[] for _ in sizes]

    for cls_id in range(NUM_CLASSES):
        cls_indices = np.where(labels == cls_id)[0].copy()
        rng.shuffle(cls_indices)
        offset = 0
        for split_i, split_total in enumerate(sizes):
            per_cls = split_total // NUM_CLASSES
            per_class_buckets[split_i].extend(cls_indices[offset : offset + per_cls].tolist())
            offset += per_cls
        if offset != len(cls_indices):
            raise ValueError(f"Class {cls_id} had {len(cls_indices)} items, consumed {offset}.")

    return [np.sort(np.array(bucket, dtype=np.int64)) for bucket in per_class_buckets]


def _compute_channel_stats(images: np.ndarray, indices: np.ndarray) -> Tuple[Tuple[float, float, float], Tuple[float, float, float]]:
    """Compute per-channel RGB mean and std in [0, 1] solely on `indices` (train_pool)."""
    subset = images[indices].astype(np.float32) / 255.0
    mean = tuple(float(x) for x in subset.mean(axis=(0, 1, 2)))
    std = tuple(float(x) for x in subset.std(axis=(0, 1, 2)))
    return mean, std


def build_and_save_splits(
    raw_dir: Path = RAW_DATA_DIR,
    splits_file: Path = SPLITS_FILE,
    seed: int = SPLIT_SEED,
    overwrite: bool = False,
) -> SplitBundle:
    """Create or load the frozen stratified splits (test, val, unlabeled, train_pool)."""
    images, labels = _load_filtered_cifar10(raw_dir)

    if splits_file.exists() and not overwrite:
        payload = json.loads(splits_file.read_text(encoding="utf-8"))
        train_pool_idx = np.array(payload["train_pool_idx"], dtype=np.int64)
        val_idx = np.array(payload["val_idx"], dtype=np.int64)
        unlabeled_idx = np.array(payload["unlabeled_idx"], dtype=np.int64)
        test_idx = np.array(payload["test_idx"], dtype=np.int64)
        mean = tuple(float(x) for x in payload["channel_mean"])
        std = tuple(float(x) for x in payload["channel_std"])
        return SplitBundle(
            images=images,
            labels=labels,
            train_pool_idx=train_pool_idx,
            val_idx=val_idx,
            unlabeled_idx=unlabeled_idx,
            test_idx=test_idx,
            channel_mean=mean,
            channel_std=std,
        )

    test_idx, val_idx, unlabeled_idx, train_pool_idx = _stratified_partition(
        labels,
        sizes=(TEST_SIZE, VAL_SIZE, UNLABELED_SIZE, TRAIN_POOL_SIZE),
        seed=seed,
    )
    mean, std = _compute_channel_stats(images, train_pool_idx)

    splits_file.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "dataset": "CIFAR-10-5class",
        "selected_cifar10_classes": list(SELECTED_CIFAR10_CLASSES),
        "class_names": list(CLASS_NAMES),
        "split_seed": seed,
        "sizes": {
            "test": len(test_idx),
            "val": len(val_idx),
            "unlabeled": len(unlabeled_idx),
            "train_pool": len(train_pool_idx),
        },
        "channel_mean": list(mean),
        "channel_std": list(std),
        "test_idx": test_idx.tolist(),
        "val_idx": val_idx.tolist(),
        "unlabeled_idx": unlabeled_idx.tolist(),
        "train_pool_idx": train_pool_idx.tolist(),
    }
    splits_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return SplitBundle(
        images=images,
        labels=labels,
        train_pool_idx=train_pool_idx,
        val_idx=val_idx,
        unlabeled_idx=unlabeled_idx,
        test_idx=test_idx,
        channel_mean=mean,
        channel_std=std,
    )


def _nested_stratified_order(
    pool_indices: np.ndarray,
    labels: np.ndarray,
    seed: int,
) -> np.ndarray:
    """Build a deterministic class-interleaved ordering of `pool_indices` for strict nesting."""
    rng = np.random.default_rng(seed)
    class_order = rng.permutation(NUM_CLASSES).tolist()

    per_class_queues: Dict[int, np.ndarray] = {}
    for cls_id in range(NUM_CLASSES):
        cls_pool = pool_indices[labels[pool_indices] == cls_id].copy()
        rng.shuffle(cls_pool)
        per_class_queues[cls_id] = cls_pool

    max_len = max(len(q) for q in per_class_queues.values())
    ordered: List[int] = []
    for round_idx in range(max_len):
        for cls_id in class_order:
            q = per_class_queues[cls_id]
            if round_idx < len(q):
                ordered.append(int(q[round_idx]))
    return np.array(ordered, dtype=np.int64)


class CifarSubsetDataset(Dataset):
    """PyTorch Dataset backed by preloaded uint8 CIFAR images and selected indices."""

    def __init__(
        self,
        images: np.ndarray,
        labels: np.ndarray,
        indices: Iterable[int],
        transform=None,
        hide_labels: bool = False,
    ) -> None:
        self.images = images
        self.labels = labels
        self.indices = np.array(list(indices), dtype=np.int64)
        self.transform = transform
        self.hide_labels = hide_labels

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        raw_idx = int(self.indices[idx])
        img = Image.fromarray(self.images[raw_idx])
        if self.transform is not None:
            img = self.transform(img)
        label = -1 if self.hide_labels else int(self.labels[raw_idx])
        return img, label


def build_base_transform(bundle: SplitBundle) -> transforms.Compose:
    """Standard tensor + train-pool normalization transform (no data augmentation)."""
    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=bundle.channel_mean, std=bundle.channel_std),
        ]
    )


def get_subset_indices(bundle: SplitBundle, n: SubsetSize, seed: int) -> np.ndarray:
    """Return reproducible, strictly nested, stratified indices of size `n` from `train_pool`."""
    ordered = _nested_stratified_order(bundle.train_pool_idx, bundle.labels, seed=seed)
    if n == "full":
        return ordered
    n_int = int(n)
    if n_int < 1 or n_int > len(ordered):
        raise ValueError(f"Subset size n={n} must be in [1, {len(ordered)}] or 'full'.")
    return ordered[:n_int]


def get_subset(
    n: SubsetSize,
    seed: int,
    transform=None,
    bundle: SplitBundle | None = None,
) -> CifarSubsetDataset:
    """Return a reproducible stratified PyTorch Dataset of `n` labeled examples from `train_pool`."""
    if bundle is None:
        bundle = build_and_save_splits()
    if transform is None:
        transform = build_base_transform(bundle)
    indices = get_subset_indices(bundle, n=n, seed=seed)
    return CifarSubsetDataset(bundle.images, bundle.labels, indices, transform=transform, hide_labels=False)


def get_eval_datasets(
    transform=None,
    bundle: SplitBundle | None = None,
) -> Tuple[CifarSubsetDataset, CifarSubsetDataset]:
    """Return (val_dataset, test_dataset). Never use test_dataset during training or tuning."""
    if bundle is None:
        bundle = build_and_save_splits()
    if transform is None:
        transform = build_base_transform(bundle)
    val_ds = CifarSubsetDataset(bundle.images, bundle.labels, bundle.val_idx, transform=transform)
    test_ds = CifarSubsetDataset(bundle.images, bundle.labels, bundle.test_idx, transform=transform)
    return val_ds, test_ds


def get_unlabeled_dataset(
    transform=None,
    bundle: SplitBundle | None = None,
    reveal_labels_for_diagnostic: bool = False,
) -> CifarSubsetDataset:
    """Return the held-out unlabeled pool (labels masked to -1 unless diagnostic flag is set)."""
    if bundle is None:
        bundle = build_and_save_splits()
    if transform is None:
        transform = build_base_transform(bundle)
    return CifarSubsetDataset(
        bundle.images,
        bundle.labels,
        bundle.unlabeled_idx,
        transform=transform,
        hide_labels=not reveal_labels_for_diagnostic,
    )


def make_normalized_tensor_dataset(
    bundle: SplitBundle,
    indices: np.ndarray,
    hide_labels: bool = False,
) -> TensorDataset:
    """Pre-tensorize and normalize `images[indices]` using `train_pool` stats for fast CPU training."""
    imgs = bundle.images[indices].astype(np.float32) / 255.0  # (N, 32, 32, 3)
    mean = np.array(bundle.channel_mean, dtype=np.float32).reshape(1, 1, 1, 3)
    std = np.array(bundle.channel_std, dtype=np.float32).reshape(1, 1, 1, 3)
    imgs = (imgs - mean) / std
    x_tensor = torch.from_numpy(np.transpose(imgs, (0, 3, 1, 2)).copy())
    if hide_labels:
        y_tensor = torch.full((len(indices),), -1, dtype=torch.long)
    else:
        y_tensor = torch.from_numpy(bundle.labels[indices].astype(np.int64))
    return TensorDataset(x_tensor, y_tensor)
