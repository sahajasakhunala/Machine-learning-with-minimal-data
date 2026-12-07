"""Phase 5: Transfer learning rescue (ImageNet-pretrained ResNet-18 linear probe vs. fine-tune)."""

from __future__ import annotations

import argparse
import json
import random
import time
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, TensorDataset
from torchvision.models import ResNet18_Weights, resnet18

from src.config import (
    DEFAULT_SEEDS,
    FIGURES_DIR,
    N_LADDER,
    NUM_CLASSES,
    RESULTS_CSV,
    RESULTS_DIR,
    TRAIN_POOL_SIZE,
)
from src.data_pipeline import build_and_save_splits, get_subset_indices
from src.phase3_regularization import upsert_results_csv

TECH_PROBE = "phase5_linear_probe"
TECH_FINETUNE = "phase5_finetune"
FIXED_STEPS = 2500
BATCH_SIZE = 64
IMG_SIZE = 128
WARMUP_STEPS = 100

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _raw_uint8_to_float(images: np.ndarray, indices: np.ndarray) -> torch.Tensor:
    imgs = images[indices].astype(np.float32) / 255.0
    return torch.from_numpy(np.transpose(imgs, (0, 3, 1, 2)).copy())


def _imagenet_normalize(x: torch.Tensor, device: torch.device) -> torch.Tensor:
    mean = torch.tensor(IMAGENET_MEAN, dtype=x.dtype, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=x.dtype, device=device).view(1, 3, 1, 1)
    return (x - mean) / std


def _augment_light_batch(xb: torch.Tensor) -> torch.Tensor:
    b, _, h, w = xb.shape
    padded = F.pad(xb, (4, 4, 4, 4), mode="reflect")
    top = torch.randint(0, 9, (b,), device=xb.device)
    left = torch.randint(0, 9, (b,), device=xb.device)
    out = torch.stack([padded[i, :, top[i] : top[i] + h, left[i] : left[i] + w] for i in range(b)], dim=0)
    flip = torch.rand(b, device=xb.device) < 0.5
    out[flip] = torch.flip(out[flip], dims=[3])
    return out


@torch.no_grad()
def extract_resnet18_features(
    images: np.ndarray,
    indices: np.ndarray,
    device: torch.device,
    img_size: int = 224,
    batch_size: int = 256,
) -> torch.Tensor:
    """Extract frozen 512-d ResNet-18 penultimate embeddings once for fast linear probing."""
    backbone = resnet18(weights=ResNet18_Weights.DEFAULT)
    backbone.fc = nn.Identity()
    backbone.eval().to(device)

    x_float = _raw_uint8_to_float(images, indices)
    feats_list: List[torch.Tensor] = []
    for start in range(0, len(x_float), batch_size):
        xb = x_float[start : start + batch_size].to(device)
        xb = F.interpolate(xb, size=(img_size, img_size), mode="bilinear", align_corners=False)
        xb = _imagenet_normalize(xb, device)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            feats = backbone(xb)
        feats_list.append(feats.float().cpu())
    return torch.cat(feats_list, dim=0)


def run_linear_probe_single(
    x_feats: torch.Tensor,
    y_labels: torch.Tensor,
    val_feats: torch.Tensor,
    val_labels: torch.Tensor,
    test_feats: torch.Tensor,
    test_labels: torch.Tensor,
    seed: int,
    device: torch.device,
) -> Tuple[float, float, float, float]:
    """Train a 512 -> 5 linear head for FIXED_STEPS on frozen ResNet-18 features."""
    set_global_seed(seed)
    head = nn.Linear(x_feats.shape[1], NUM_CLASSES).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-3)

    x_dev = x_feats.to(device)
    y_dev = y_labels.to(device)
    n_items = len(x_dev)
    gen = torch.Generator().manual_seed(seed)

    t0 = time.perf_counter()
    head.train()
    for _ in range(FIXED_STEPS):
        idx = torch.randint(0, n_items, (BATCH_SIZE,), generator=gen)
        optimizer.zero_grad()
        loss = criterion(head(x_dev[idx]), y_dev[idx])
        loss.backward()
        optimizer.step()
    elapsed = time.perf_counter() - t0

    head.eval()
    with torch.no_grad():
        val_pred = head(val_feats.to(device)).argmax(dim=1).cpu().numpy()
        test_pred = head(test_feats.to(device)).argmax(dim=1).cpu().numpy()
    val_acc = float((val_pred == val_labels.numpy()).mean())
    test_acc = float((test_pred == test_labels.numpy()).mean())
    macro_f1 = float(f1_score(test_labels.numpy(), test_pred, labels=list(range(NUM_CLASSES)), average="macro", zero_division=0))
    return test_acc, macro_f1, val_acc, elapsed


def _eval_finetune_model(model: nn.Module, x_raw: torch.Tensor, y_labels: torch.Tensor, device: torch.device, img_size: int = 128) -> Tuple[float, float]:
    model.eval()
    preds: List[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(x_raw), 256):
            xb = x_raw[start : start + 256].to(device)
            xb = F.interpolate(xb, size=(img_size, img_size), mode="bilinear", align_corners=False)
            xb = _imagenet_normalize(xb, device)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = model(xb)
            preds.append(logits.argmax(dim=1).cpu().numpy())
    y_pred = np.concatenate(preds)
    y_true = y_labels.numpy()
    acc = float((y_pred == y_true).mean())
    macro_f1 = float(f1_score(y_true, y_pred, labels=list(range(NUM_CLASSES)), average="macro", zero_division=0))
    return acc, macro_f1


def run_finetune_single(
    x_raw: torch.Tensor,
    y_labels: torch.Tensor,
    val_raw: torch.Tensor,
    val_labels: torch.Tensor,
    test_raw: torch.Tensor,
    test_labels: torch.Tensor,
    seed: int,
    device: torch.device,
    img_size: int = 128,
) -> Tuple[float, float, float, float]:
    """Fine-tune all ResNet-18 layers with differential LR for FIXED_STEPS (final-step eval)."""
    set_global_seed(seed)
    model = resnet18(weights=ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
    model.to(device)

    backbone_params = [p for n, p in model.named_parameters() if not n.startswith("fc.")]
    head_params = list(model.fc.parameters())
    optimizer = torch.optim.AdamW(
        [{"params": backbone_params, "lr": 1e-4}, {"params": head_params, "lr": 1e-3}],
        weight_decay=1e-4,
    )
    def _lr_lambda(step_idx: int) -> float:
        if step_idx < WARMUP_STEPS:
            return float(step_idx + 1) / float(WARMUP_STEPS)
        progress = float(step_idx - WARMUP_STEPS) / float(max(1, FIXED_STEPS - WARMUP_STEPS))
        return 0.5 * (1.0 + float(np.cos(np.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)
    criterion = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    x_dev = x_raw.to(device)
    y_dev = y_labels.to(device)
    n_items = len(x_dev)
    gen = torch.Generator().manual_seed(seed)

    t0 = time.perf_counter()
    model.train()
    for _ in range(FIXED_STEPS):
        idx = torch.randint(0, n_items, (BATCH_SIZE,), generator=gen).to(device)
        xb = x_dev[idx]
        xb = F.interpolate(xb, size=(img_size, img_size), mode="bilinear", align_corners=False)
        xb = _imagenet_normalize(xb, device)
        optimizer.zero_grad()
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            loss = criterion(model(xb), y_dev[idx])
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
    elapsed = time.perf_counter() - t0

    val_acc, _ = _eval_finetune_model(model, val_raw, val_labels, device, img_size=img_size)
    test_acc, macro_f1 = _eval_finetune_model(model, test_raw, test_labels, device, img_size=img_size)
    return test_acc, macro_f1, val_acc, elapsed


def plot_phase5_curve(df_all: pd.DataFrame, threshold_acc: float, out_path) -> None:
    """Plot Phase 5 (Linear Probe vs. Fine-Tune) overlaid on Phases 2–4."""
    fig, ax = plt.subplots(figsize=(10.2, 6.2))
    styles = [
        ("phase2_baseline", "Phase 2: Baseline (SmallCNN scratch)", "#1f77b4", "--"),
        ("phase4_aug_light", "Phase 4a: + Reg & Light Aug (scratch)", "#2ca02c", "-."),
        (TECH_PROBE, "Phase 5a: ResNet-18 Linear Probe (frozen)", "#d62728", "-"),
        (TECH_FINETUNE, "Phase 5b: ResNet-18 Fine-Tune (unfrozen)", "#8c564b", "-"),
    ]
    tick_vals = None
    for tech, label, color, ls in styles:
        sub = df_all[df_all["technique"] == tech]
        if sub.empty:
            continue
        grouped = sub.groupby("n_numeric")["test_accuracy"].agg(["mean", "std"]).reset_index().sort_values("n_numeric")
        x = grouped["n_numeric"].to_numpy()
        y = grouped["mean"].to_numpy()
        y_std = grouped["std"].fillna(0.0).to_numpy()
        tick_vals = grouped["n_numeric"].tolist()
        ax.plot(x, y, marker="o", color=color, linestyle=ls, linewidth=2.3, markersize=5.5, label=label)
        ax.fill_between(x, np.clip(y - y_std, 0.0, 1.0), np.clip(y + y_std, 0.0, 1.0), color=color, alpha=0.12)

    ax.axhline(1.0 / NUM_CLASSES, color="#7f7f7f", linestyle=":", linewidth=1.3, label=f"5-class chance / n=1 ceiling ({1/NUM_CLASSES:.0%})")
    ax.axhline(threshold_acc, color="#d62728", linestyle="--", linewidth=1.6, alpha=0.75, label=f"90% baseline threshold ({threshold_acc:.1%})")

    ax.set_xscale("log")
    tick_labels = ["full\n(11k)" if v == TRAIN_POOL_SIZE else str(int(v)) for v in tick_vals]
    ax.set_xticks(tick_vals)
    ax.set_xticklabels(tick_labels)
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel("Labeled Training Set Size n (log scale; 'full' plotted at n=11,000)")
    ax.set_ylabel("Frozen Test Set Accuracy")
    ax.set_title(
        "Phase 5: Transfer Learning Rescue (ImageNet ResNet-18) vs. From-Scratch (5 Seeds/Rung)\n"
        f"Linear Probe vs. Full Fine-Tuning ({FIXED_STEPS} fixed steps, final-step eval)  |  90% Threshold = {threshold_acc:.1%}",
        fontsize=10.0,
        fontweight="bold",
        pad=10,
    )
    ax.grid(True, which="both", linestyle=":", alpha=0.45)
    ax.legend(loc="lower right", frameon=True, fontsize=8.5)

    caption = (
        "Note: Pretrained ResNet-18 (ImageNet-1K) evaluated at the matched 2,500-step final-step protocol.\n"
        "Linear probing avoids overfitting 11M weights at tiny n, while full fine-tuning scales higher once n is sufficient."
    )
    fig.text(0.5, 0.012, caption, ha="center", va="bottom", fontsize=8.5, color="#333333")
    plt.tight_layout(rect=[0.0, 0.07, 1.0, 1.0])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def run_phase5(resume: bool = True) -> pd.DataFrame:
    """Execute Phase 5 (Linear Probe + Fine-Tune) across all 10 rungs and 5 seeds."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Phase 5 on device={device}", flush=True)
    bundle = build_and_save_splits()

    ckpt_path = RESULTS_DIR / "phase5_checkpoint.csv"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    completed: Dict[Tuple[str, str, int], dict] = {}
    if resume and ckpt_path.exists():
        for rec in pd.read_csv(ckpt_path).to_dict("records"):
            rec["n"] = str(rec["n"])
            completed[(str(rec["technique"]), rec["n"], int(rec["seed"]))] = rec

    # Precompute frozen 128x128 ResNet-18 embeddings (matching fine-tune resolution, no aug)
    print(f"Extracting frozen {IMG_SIZE}x{IMG_SIZE} ResNet-18 features for train_pool, val, and test...", flush=True)
    pool_feats = extract_resnet18_features(bundle.images, bundle.train_pool_idx, device=device, img_size=IMG_SIZE)
    val_feats = extract_resnet18_features(bundle.images, bundle.val_idx, device=device, img_size=IMG_SIZE)
    test_feats = extract_resnet18_features(bundle.images, bundle.test_idx, device=device, img_size=IMG_SIZE)
    pool_idx_to_pos = {int(idx): pos for pos, idx in enumerate(bundle.train_pool_idx.tolist())}

    val_labels = torch.from_numpy(bundle.labels[bundle.val_idx].astype(np.int64))
    test_labels = torch.from_numpy(bundle.labels[bundle.test_idx].astype(np.int64))

    val_raw = _raw_uint8_to_float(bundle.images, bundle.val_idx)
    test_raw = _raw_uint8_to_float(bundle.images, bundle.test_idx)

    all_rows: List[Dict[str, object]] = []

    # 1. Linear Probe
    print("=== Running Phase 5a (phase5_linear_probe) ===", flush=True)
    for rung in N_LADDER:
        nk = str(rung)
        n_numeric = TRAIN_POOL_SIZE if rung == "full" else int(rung)
        rung_accs: List[float] = []
        for seed in DEFAULT_SEEDS:
            key = (TECH_PROBE, nk, seed)
            if key in completed:
                rec = completed[key]
                all_rows.append(rec)
                rung_accs.append(float(rec["test_accuracy"]))
                continue
            sub_idx = get_subset_indices(bundle, n=rung, seed=seed)
            pos = [pool_idx_to_pos[int(i)] for i in sub_idx]
            x_f = pool_feats[pos]
            y_l = torch.from_numpy(bundle.labels[sub_idx].astype(np.int64))
            test_acc, macro_f1, val_acc, elapsed = run_linear_probe_single(
                x_f, y_l, val_feats, val_labels, test_feats, test_labels, seed=seed, device=device
            )
            rung_accs.append(test_acc)
            rec = {
                "technique": TECH_PROBE,
                "n": nk,
                "n_numeric": n_numeric,
                "seed": seed,
                "steps": FIXED_STEPS,
                "test_accuracy": test_acc,
                "macro_f1": macro_f1,
                "val_accuracy": val_acc,
                "train_time_sec": round(elapsed, 3),
                "notes": f"resnet18_frozen_probe; res={IMG_SIZE}; no_aug; ckpt=final_step; steps={FIXED_STEPS}",
            }
            all_rows.append(rec)
            pd.DataFrame(all_rows).to_csv(ckpt_path, index=False)
        print(f"  probe n={nk:>4}: test_acc = {np.mean(rung_accs):.3f} ± {np.std(rung_accs, ddof=1):.3f}", flush=True)

    # 2. Full Fine-Tune
    print("=== Running Phase 5b (phase5_finetune) ===", flush=True)
    for rung in N_LADDER:
        nk = str(rung)
        n_numeric = TRAIN_POOL_SIZE if rung == "full" else int(rung)
        rung_accs = []
        for seed in DEFAULT_SEEDS:
            key = (TECH_FINETUNE, nk, seed)
            if key in completed:
                rec = completed[key]
                all_rows.append(rec)
                rung_accs.append(float(rec["test_accuracy"]))
                print(f"  [finetune n={nk:>4}, seed={seed}] (resumed) test_acc={rec['test_accuracy']:.4f}", flush=True)
                continue
            sub_idx = get_subset_indices(bundle, n=rung, seed=seed)
            x_raw = _raw_uint8_to_float(bundle.images, sub_idx)
            y_l = torch.from_numpy(bundle.labels[sub_idx].astype(np.int64))
            test_acc, macro_f1, val_acc, elapsed = run_finetune_single(
                x_raw, y_l, val_raw, val_labels, test_raw, test_labels, seed=seed, device=device, img_size=IMG_SIZE
            )
            rung_accs.append(test_acc)
            rec = {
                "technique": TECH_FINETUNE,
                "n": nk,
                "n_numeric": n_numeric,
                "seed": seed,
                "steps": FIXED_STEPS,
                "test_accuracy": test_acc,
                "macro_f1": macro_f1,
                "val_accuracy": val_acc,
                "train_time_sec": round(elapsed, 3),
                "notes": f"resnet18_finetune; res={IMG_SIZE}; no_aug; warmup={WARMUP_STEPS}_cosine; ckpt=final_step; steps={FIXED_STEPS}",
            }
            all_rows.append(rec)
            pd.DataFrame(all_rows).to_csv(ckpt_path, index=False)
            print(f"  [finetune n={nk:>4}, seed={seed}] test_acc={test_acc:.4f}, val_acc={val_acc:.4f}, time={elapsed:.1f}s", flush=True)
        print(f"  finetune n={nk:>4}: test_acc = {np.mean(rung_accs):.3f} ± {np.std(rung_accs, ddof=1):.3f}", flush=True)

    df_p5 = pd.DataFrame(all_rows)
    df_p5["n"] = df_p5["n"].astype(str)
    for tech in (TECH_PROBE, TECH_FINETUNE):
        df_all = upsert_results_csv(df_p5[df_p5["technique"] == tech], tech, RESULTS_CSV)

    summary = {"steps": FIXED_STEPS, "checkpoint_policy": "final_step", "variants": {}}
    for tech in (TECH_PROBE, TECH_FINETUNE):
        sub_t = df_p5[df_p5["technique"] == tech]
        rungs_out = {}
        for rung in N_LADDER:
            nk = str(rung)
            sub = sub_t[sub_t["n"] == nk]
            rungs_out[nk] = {
                "n_numeric": int(sub["n_numeric"].iloc[0]),
                "test_accuracy_mean": float(sub["test_accuracy"].mean()),
                "test_accuracy_std": float(sub["test_accuracy"].std(ddof=1)),
                "test_accuracy_min": float(sub["test_accuracy"].min()),
                "test_accuracy_max": float(sub["test_accuracy"].max()),
                "per_seed_test_accuracy": {str(int(s)): float(a) for s, a in zip(sub["seed"], sub["test_accuracy"])},
            }
        summary["variants"][tech] = rungs_out
    (RESULTS_DIR / "phase5_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    thresh = json.loads((RESULTS_DIR / "reliability_threshold.json").read_text(encoding="utf-8"))
    plot_phase5_curve(df_all, threshold_acc=thresh["reliability_threshold_accuracy"], out_path=FIGURES_DIR / "phase5_transfer_curve.png")
    print("Phase 5 complete.", flush=True)
    return df_p5


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Phase 5: ResNet-18 transfer learning sweep.")
    parser.add_argument("--plot-only", action="store_true", help="Re-render Phase 5 figure from CSV.")
    parser.add_argument("--no-resume", action="store_true", help="Re-run from scratch.")
    args = parser.parse_args()
    if args.plot_only:
        df_all = pd.read_csv(RESULTS_CSV)
        thresh = json.loads((RESULTS_DIR / "reliability_threshold.json").read_text(encoding="utf-8"))
        plot_phase5_curve(df_all, threshold_acc=thresh["reliability_threshold_accuracy"], out_path=FIGURES_DIR / "phase5_transfer_curve.png")
        print("Re-rendered Phase 5 figure.")
    else:
        run_phase5(resume=not args.no_resume)
