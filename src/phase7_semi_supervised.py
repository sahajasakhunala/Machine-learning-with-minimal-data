"""Phase 7: Semi-supervised learning (3-round pseudo-labeling + lightweight FixMatch)."""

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
from torch.utils.data import DataLoader

from src.config import (
    DEFAULT_SEEDS,
    FIGURES_DIR,
    N_LADDER,
    NUM_CLASSES,
    RESULTS_CSV,
    RESULTS_DIR,
    TRAIN_POOL_SIZE,
)
from src.data_pipeline import build_and_save_splits, get_subset_indices, make_normalized_tensor_dataset
from src.models import SmallCNN
from src.phase3_regularization import upsert_results_csv
from src.phase4_augmentation import _augment_light, _make_raw_float_tensors

TECH_PSEUDO = "phase7_pseudo_label"
TECH_FIXMATCH = "phase7_fixmatch"
FIXED_STEPS = 2500
ROUND_STEPS = (834, 833, 833)  # sum == 2500
BATCH_SIZE = 64
CONF_THRESHOLD = 0.90  # Pre-registered fixed threshold (untuned)
FALLBACK_TOP_K = 64


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _eval_model(model: nn.Module, loader: DataLoader, device: torch.device) -> Tuple[float, float]:
    model.eval()
    preds, targets = [], []
    with torch.no_grad():
        for xb, yb in loader:
            preds.append(model(xb.to(device)).argmax(dim=1).cpu().numpy())
            targets.append(yb.numpy())
    y_pred = np.concatenate(preds)
    y_true = np.concatenate(targets)
    acc = float((y_pred == y_true).mean())
    macro_f1 = float(f1_score(y_true, y_pred, labels=list(range(NUM_CLASSES)), average="macro", zero_division=0))
    return acc, macro_f1


@torch.no_grad()
def _score_unlabeled_and_diagnose(
    model: nn.Module,
    x_unlabeled: torch.Tensor,
    y_unlabeled_true_diag_only: np.ndarray,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, dict]:
    """Score unlabeled pool with frozen model; read true labels ONLY post-hoc for diagnostic."""
    model.eval()
    probs_list = []
    for start in range(0, len(x_unlabeled), 256):
        logits = model(x_unlabeled[start : start + 256].to(device))
        probs_list.append(F.softmax(logits, dim=1).cpu())
    probs = torch.cat(probs_list, dim=0)
    max_probs, pseudo_labels = probs.max(dim=1)

    mask = max_probs >= CONF_THRESHOLD
    thresh_count = int(mask.sum().item())
    thresh_coverage = thresh_count / float(len(x_unlabeled))
    fallback_used = thresh_count < FALLBACK_TOP_K

    if fallback_used:
        top_idx = torch.topk(max_probs, k=FALLBACK_TOP_K).indices
        selected_idx = top_idx
    else:
        selected_idx = torch.where(mask)[0]

    sel_preds = pseudo_labels[selected_idx].numpy()
    sel_true = y_unlabeled_true_diag_only[selected_idx.numpy()]
    pseudo_acc = float((sel_preds == sel_true).mean()) if len(sel_preds) > 0 else 0.0

    diag = {
        "threshold_count": thresh_count,
        "threshold_coverage": round(thresh_coverage, 4),
        "fallback_used": fallback_used,
        "selected_count": int(len(selected_idx)),
        "pseudo_label_accuracy": round(pseudo_acc, 4),
    }
    return x_unlabeled[selected_idx], pseudo_labels[selected_idx], diag


def run_pseudo_label_single(
    x_labeled: torch.Tensor,
    y_labeled: torch.Tensor,
    x_unlabeled: torch.Tensor,
    y_unlabeled_true_diag_only: np.ndarray,
    val_loader: DataLoader,
    test_loader: DataLoader,
    seed: int,
    device: torch.device,
) -> Tuple[float, float, float, float, List[dict]]:
    """3-round self-training (834 + 833 + 833 = 2,500 steps), logging post-hoc pseudo-label accuracy."""
    set_global_seed(seed)
    model = SmallCNN(num_classes=NUM_CLASSES, base_channels=32, dropout=0.0).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=0.0)
    criterion = nn.CrossEntropyLoss()

    x_lab_dev, y_lab_dev = x_labeled.to(device), y_labeled.to(device)
    gen = torch.Generator().manual_seed(seed)
    half_b = BATCH_SIZE // 2
    round_diags: List[dict] = []

    t0 = time.perf_counter()
    # Round 0: labeled only
    model.train()
    for _ in range(ROUND_STEPS[0]):
        idx = torch.randint(0, len(x_lab_dev), (BATCH_SIZE,), generator=gen)
        optimizer.zero_grad()
        loss = criterion(model(x_lab_dev[idx]), y_lab_dev[idx])
        loss.backward()
        optimizer.step()

    # Rounds 1 & 2: 50% labeled + 50% pseudo-labeled
    for r_idx in (1, 2):
        x_pl, y_pl, diag = _score_unlabeled_and_diagnose(model, x_unlabeled, y_unlabeled_true_diag_only, device)
        diag["round"] = r_idx
        round_diags.append(diag)
        x_pl_dev, y_pl_dev = x_pl.to(device), y_pl.to(device)

        model.train()
        for _ in range(ROUND_STEPS[r_idx]):
            idx_l = torch.randint(0, len(x_lab_dev), (half_b,), generator=gen)
            idx_u = torch.randint(0, len(x_pl_dev), (half_b,), generator=gen)
            xb = torch.cat([x_lab_dev[idx_l], x_pl_dev[idx_u]], dim=0)
            yb = torch.cat([y_lab_dev[idx_l], y_pl_dev[idx_u]], dim=0)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()

    elapsed = time.perf_counter() - t0
    val_acc, _ = _eval_model(model, val_loader, device)
    test_acc, macro_f1 = _eval_model(model, test_loader, device)
    return test_acc, macro_f1, val_acc, elapsed, round_diags


def _augment_strong_images_only(xb: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    """Crop+Flip + brightness/contrast jitter + Cutout (without Mixup) for FixMatch strong branch."""
    b, _, h, w = xb.shape
    padded = F.pad(xb, (4, 4, 4, 4), mode="reflect")
    top = torch.randint(0, 9, (b,))
    left = torch.randint(0, 9, (b,))
    out = torch.stack([padded[i, :, top[i] : top[i] + h, left[i] : left[i] + w] for i in range(b)], dim=0)
    flip_mask = torch.rand(b) < 0.5
    out[flip_mask] = torch.flip(out[flip_mask], dims=[3])

    bright = 1.0 + (torch.rand(b, 1, 1, 1) - 0.5) * 0.5
    contrast = 1.0 + (torch.rand(b, 1, 1, 1) - 0.5) * 0.5
    img_mean = out.mean(dim=(2, 3), keepdim=True)
    out = torch.clamp((out - img_mean) * contrast + img_mean * bright, 0.0, 1.0)

    erase_mask = torch.rand(b) < 0.5
    for i in range(b):
        if erase_mask[i]:
            eh = int(torch.randint(8, 15, (1,)).item())
            ew = int(torch.randint(8, 15, (1,)).item())
            ey = int(torch.randint(0, h - eh + 1, (1,)).item())
            ex = int(torch.randint(0, w - ew + 1, (1,)).item())
            out[i, :, ey : ey + eh, ex : ex + ew] = 0.0
    return (out - mean) / std


def run_fixmatch_single(
    x_lab_raw: torch.Tensor,
    y_lab: torch.Tensor,
    x_unlab_raw: torch.Tensor,
    mean_t: torch.Tensor,
    std_t: torch.Tensor,
    val_loader: DataLoader,
    test_loader: DataLoader,
    seed: int,
    device: torch.device,
) -> Tuple[float, float, float, float, float]:
    """Train SmallCNN with lightweight FixMatch (weak/strong consistency, conf>=0.90, lambda_u=1.0)."""
    set_global_seed(seed)
    model = SmallCNN(num_classes=NUM_CLASSES, base_channels=32, dropout=0.0).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=0.0)
    criterion = nn.CrossEntropyLoss(reduction="none")

    gen = torch.Generator().manual_seed(seed)
    mask_rates: List[float] = []

    t0 = time.perf_counter()
    model.train()
    for _ in range(FIXED_STEPS):
        idx_l = torch.randint(0, len(x_lab_raw), (BATCH_SIZE,), generator=gen)
        idx_u = torch.randint(0, len(x_unlab_raw), (BATCH_SIZE,), generator=gen)

        xb_l = _augment_light(x_lab_raw[idx_l], mean_t, std_t).to(device)
        yb_l = y_lab[idx_l].to(device)

        u_raw = x_unlab_raw[idx_u]
        xb_u_weak = _augment_light(u_raw, mean_t, std_t).to(device)
        xb_u_strong = _augment_strong_images_only(u_raw, mean_t, std_t).to(device)

        with torch.no_grad():
            probs_w = F.softmax(model(xb_u_weak), dim=1)
            max_p, pseudo_u = probs_w.max(dim=1)
            mask = (max_p >= CONF_THRESHOLD).float()
        mask_rates.append(float(mask.mean().item()))

        optimizer.zero_grad()
        loss_sup = criterion(model(xb_l), yb_l).mean()
        loss_unsup = (criterion(model(xb_u_strong), pseudo_u) * mask).mean()
        loss = loss_sup + 1.0 * loss_unsup
        loss.backward()
        optimizer.step()

    elapsed = time.perf_counter() - t0
    val_acc, _ = _eval_model(model, val_loader, device)
    test_acc, macro_f1 = _eval_model(model, test_loader, device)
    return test_acc, macro_f1, val_acc, elapsed, float(np.mean(mask_rates))


def plot_phase7_curves(df_all: pd.DataFrame, diag_summary: dict, threshold_acc: float) -> None:
    """Render Phase 7 learning curves and confirmation-bias diagnostic figure."""
    fig, ax = plt.subplots(figsize=(10.2, 6.2))
    styles = [
        ("phase2_baseline", "Phase 2: Baseline (SmallCNN scratch, no aug)", "#1f77b4", "--"),
        ("phase4_aug_strong", "Phase 4b: + Strong Aug (FixMatch control)", "#9467bd", "-."),
        (TECH_PSEUDO, "Phase 7a: Pseudo-Labeling (3 rounds, 10k unlabeled)", "#17becf", "-"),
        (TECH_FIXMATCH, "Phase 7b: FixMatch Consistency (10k unlabeled)", "#e377c2", "-"),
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
        ax.plot(x, y, marker="o", color=color, linestyle=ls, linewidth=2.2, markersize=5.5, label=label)
        ax.fill_between(x, np.clip(y - y_std, 0.0, 1.0), np.clip(y + y_std, 0.0, 1.0), color=color, alpha=0.11)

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
        "Phase 7: Semi-Supervised Learning (Pseudo-Labeling & FixMatch on 10k Unlabeled)\n"
        f"Same SmallCNN ({FIXED_STEPS} fixed steps, conf >= {CONF_THRESHOLD:.2f}, final-step eval)  |  90% Threshold = {threshold_acc:.1%}",
        fontsize=10.0,
        fontweight="bold",
        pad=10,
    )
    ax.grid(True, which="both", linestyle=":", alpha=0.45)
    ax.legend(loc="lower right", frameon=True, fontsize=8.4)
    caption = (
        "Note: Pseudo-labeling uses 3 rounds (834+833+833 steps) with top-64 fallback when <64 examples clear 0.90.\n"
        "FixMatch adds weak-strong consistency regularization; primary contrast is against Phase 4b (same strong-aug family)."
    )
    fig.text(0.5, 0.012, caption, ha="center", va="bottom", fontsize=8.5, color="#333333")
    plt.tight_layout(rect=[0.0, 0.07, 1.0, 1.0])
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / "phase7_semi_supervised_curve.png", dpi=180)
    plt.close(fig)

    # Diagnostic plot: Pseudo-label accuracy & threshold coverage over rounds across all rungs
    if diag_summary:
        rungs_sorted = sorted(diag_summary.keys(), key=lambda k: TRAIN_POOL_SIZE if k == "full" else int(k))
        x_pos = np.arange(len(rungs_sorted))
        r1_acc = [diag_summary[r]["round_1_pseudo_acc_mean"] for r in rungs_sorted]
        r2_acc = [diag_summary[r]["round_2_pseudo_acc_mean"] for r in rungs_sorted]
        r1_cov = [diag_summary[r]["round_1_threshold_coverage_mean"] for r in rungs_sorted]
        r2_cov = [diag_summary[r]["round_2_threshold_coverage_mean"] for r in rungs_sorted]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.0))
        ax1.plot(x_pos, r1_acc, marker="o", label="Round 1 Pseudo-Label Acc", color="#1f77b4", lw=2.0)
        ax1.plot(x_pos, r2_acc, marker="s", label="Round 2 Pseudo-Label Acc", color="#ff7f0e", lw=2.0)
        ax1.axhline(0.20, color="#7f7f7f", linestyle=":", label="5-class chance (20%)")
        ax1.set_xticks(x_pos)
        ax1.set_xticklabels(rungs_sorted, rotation=30)
        ax1.set_ylim(0.0, 1.0)
        ax1.set_xlabel("Labeled Subset Size n")
        ax1.set_ylabel("True Accuracy of Selected Pseudo-Labels")
        ax1.set_title("Confirmation-Bias Diagnostic: Pseudo-Label Accuracy", fontweight="bold")
        ax1.grid(True, linestyle=":", alpha=0.5)
        ax1.legend(loc="lower right", fontsize=8.5)

        ax2.plot(x_pos, r1_cov, marker="o", label="Round 1 Coverage (conf >= 0.90)", color="#2ca02c", lw=2.0)
        ax2.plot(x_pos, r2_cov, marker="s", label="Round 2 Coverage (conf >= 0.90)", color="#d62728", lw=2.0)
        ax2.set_xticks(x_pos)
        ax2.set_xticklabels(rungs_sorted, rotation=30)
        ax2.set_ylim(0.0, 1.0)
        ax2.set_xlabel("Labeled Subset Size n")
        ax2.set_ylabel("Fraction of 10k Unlabeled Pool >= 0.90")
        ax2.set_title("Threshold Coverage (Top-64 Fallback Triggered at Low Coverage)", fontweight="bold")
        ax2.grid(True, linestyle=":", alpha=0.5)
        ax2.legend(loc="upper left", fontsize=8.5)

        plt.tight_layout()
        fig.savefig(FIGURES_DIR / "phase7_pseudo_diagnostic.png", dpi=180)
        plt.close(fig)


def run_phase7(mode: str = "all", resume: bool = True) -> pd.DataFrame:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Phase 7 (mode={mode}) on device={device}", flush=True)
    bundle = build_and_save_splits()

    val_ds = make_normalized_tensor_dataset(bundle, bundle.val_idx)
    test_ds = make_normalized_tensor_dataset(bundle, bundle.test_idx)
    val_loader = DataLoader(val_ds, batch_size=256, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=256, shuffle=False, num_workers=0)

    # Unlabeled tensors with labels hidden (-1) during training; true labels kept ONLY for post-hoc diagnostic
    unlabeled_ds = make_normalized_tensor_dataset(bundle, bundle.unlabeled_idx, hide_labels=True)
    x_unlabeled_norm = unlabeled_ds.tensors[0]
    y_unlabeled_true_diag_only = bundle.labels[bundle.unlabeled_idx].astype(np.int64)

    x_unlab_raw, _ = _make_raw_float_tensors(bundle, bundle.unlabeled_idx)
    mean_t = torch.tensor(bundle.channel_mean, dtype=torch.float32).view(1, 3, 1, 1)
    std_t = torch.tensor(bundle.channel_std, dtype=torch.float32).view(1, 3, 1, 1)

    ckpt_path = RESULTS_DIR / "phase7_checkpoint.csv"
    diag_path = RESULTS_DIR / "phase7_pseudo_diagnostic.json"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    completed: Dict[Tuple[str, str, int], dict] = {}
    if resume and ckpt_path.exists():
        for rec in pd.read_csv(ckpt_path).to_dict("records"):
            rec["n"] = str(rec["n"])
            completed[(str(rec["technique"]), rec["n"], int(rec["seed"]))] = rec

    diag_raw: Dict[str, List[dict]] = {}
    if resume and diag_path.exists():
        prev_diag = json.loads(diag_path.read_text(encoding="utf-8"))
        diag_raw = prev_diag.get("per_rung_seed_records", {})

    all_rows: List[Dict[str, object]] = list(completed.values())

    if mode in ("all", "pseudo"):
        print("=== Running Phase 7a (phase7_pseudo_label) ===", flush=True)
        for rung in N_LADDER:
            nk = str(rung)
            n_numeric = TRAIN_POOL_SIZE if rung == "full" else int(rung)
            rung_accs: List[float] = []
            if nk not in diag_raw:
                diag_raw[nk] = []
            for seed in DEFAULT_SEEDS:
                key = (TECH_PSEUDO, nk, seed)
                if key in completed:
                    rung_accs.append(float(completed[key]["test_accuracy"]))
                    continue
                sub_idx = get_subset_indices(bundle, n=rung, seed=seed)
                train_ds = make_normalized_tensor_dataset(bundle, sub_idx)
                test_acc, macro_f1, val_acc, elapsed, r_diags = run_pseudo_label_single(
                    train_ds.tensors[0],
                    train_ds.tensors[1],
                    x_unlabeled_norm,
                    y_unlabeled_true_diag_only,
                    val_loader,
                    test_loader,
                    seed=seed,
                    device=device,
                )
                rung_accs.append(test_acc)
                diag_raw[nk].append({"seed": seed, "rounds": r_diags})
                fb_str = f"r1_fb={r_diags[0]['fallback_used']},r2_fb={r_diags[1]['fallback_used']}"
                rec = {
                    "technique": TECH_PSEUDO,
                    "n": nk,
                    "n_numeric": n_numeric,
                    "seed": seed,
                    "steps": FIXED_STEPS,
                    "test_accuracy": test_acc,
                    "macro_f1": macro_f1,
                    "val_accuracy": val_acc,
                    "train_time_sec": round(elapsed, 3),
                    "notes": f"pseudo_3rounds; conf>={CONF_THRESHOLD}; topk_fallback={FALLBACK_TOP_K}; {fb_str}; ckpt=final_step; steps={FIXED_STEPS}",
                }
                completed[key] = rec
                all_rows = list(completed.values())
                pd.DataFrame(all_rows).to_csv(ckpt_path, index=False)
            print(
                f"  pseudo n={nk:>4}: test_acc = {np.mean(rung_accs):.3f} ± {np.std(rung_accs, ddof=1):.3f}",
                flush=True,
            )

        diag_summary = {}
        for nk, seed_recs in diag_raw.items():
            r1_accs = [s["rounds"][0]["pseudo_label_accuracy"] for s in seed_recs]
            r2_accs = [s["rounds"][1]["pseudo_label_accuracy"] for s in seed_recs]
            r1_covs = [s["rounds"][0]["threshold_coverage"] for s in seed_recs]
            r2_covs = [s["rounds"][1]["threshold_coverage"] for s in seed_recs]
            r1_fbs = sum(1 for s in seed_recs if s["rounds"][0]["fallback_used"])
            r2_fbs = sum(1 for s in seed_recs if s["rounds"][1]["fallback_used"])
            diag_summary[nk] = {
                "round_1_pseudo_acc_mean": round(float(np.mean(r1_accs)), 4),
                "round_2_pseudo_acc_mean": round(float(np.mean(r2_accs)), 4),
                "round_1_threshold_coverage_mean": round(float(np.mean(r1_covs)), 4),
                "round_2_threshold_coverage_mean": round(float(np.mean(r2_covs)), 4),
                "round_1_fallback_count": r1_fbs,
                "round_2_fallback_count": r2_fbs,
            }
        diag_path.write_text(
            json.dumps({"summary_by_rung": diag_summary, "per_rung_seed_records": diag_raw}, indent=2),
            encoding="utf-8",
        )

    if mode in ("all", "fixmatch"):
        print("=== Running Phase 7b (phase7_fixmatch) ===", flush=True)
        for rung in N_LADDER:
            nk = str(rung)
            n_numeric = TRAIN_POOL_SIZE if rung == "full" else int(rung)
            rung_accs = []
            for seed in DEFAULT_SEEDS:
                key = (TECH_FIXMATCH, nk, seed)
                if key in completed:
                    rung_accs.append(float(completed[key]["test_accuracy"]))
                    continue
                sub_idx = get_subset_indices(bundle, n=rung, seed=seed)
                x_lab_raw, y_lab = _make_raw_float_tensors(bundle, sub_idx)
                test_acc, macro_f1, val_acc, elapsed, mask_rate = run_fixmatch_single(
                    x_lab_raw, y_lab, x_unlab_raw, mean_t, std_t, val_loader, test_loader, seed=seed, device=device
                )
                rung_accs.append(test_acc)
                rec = {
                    "technique": TECH_FIXMATCH,
                    "n": nk,
                    "n_numeric": n_numeric,
                    "seed": seed,
                    "steps": FIXED_STEPS,
                    "test_accuracy": test_acc,
                    "macro_f1": macro_f1,
                    "val_accuracy": val_acc,
                    "train_time_sec": round(elapsed, 3),
                    "notes": f"fixmatch_consistency; conf>={CONF_THRESHOLD}; mask_rate={mask_rate:.3f}; ckpt=final_step; steps={FIXED_STEPS}",
                }
                completed[key] = rec
                all_rows = list(completed.values())
                pd.DataFrame(all_rows).to_csv(ckpt_path, index=False)
            print(
                f"  fixmatch n={nk:>4}: test_acc = {np.mean(rung_accs):.3f} ± {np.std(rung_accs, ddof=1):.3f}",
                flush=True,
            )

    df_p7 = pd.DataFrame(list(completed.values()))
    df_p7["n"] = df_p7["n"].astype(str)
    df_all = pd.read_csv(RESULTS_CSV) if RESULTS_CSV.exists() else pd.DataFrame()
    for tech in (TECH_PSEUDO, TECH_FIXMATCH):
        sub_t = df_p7[df_p7["technique"] == tech]
        if not sub_t.empty:
            df_all = upsert_results_csv(sub_t, tech, RESULTS_CSV)

    summary = {"steps": FIXED_STEPS, "conf_threshold": CONF_THRESHOLD, "fallback_top_k": FALLBACK_TOP_K, "checkpoint_policy": "final_step", "variants": {}}
    for tech in (TECH_PSEUDO, TECH_FIXMATCH):
        sub_t = df_p7[df_p7["technique"] == tech]
        if sub_t.empty:
            continue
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
    (RESULTS_DIR / "phase7_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    diag_summary_out = json.loads(diag_path.read_text(encoding="utf-8")).get("summary_by_rung", {}) if diag_path.exists() else {}
    thresh = json.loads((RESULTS_DIR / "reliability_threshold.json").read_text(encoding="utf-8"))
    plot_phase7_curves(df_all, diag_summary_out, threshold_acc=thresh["reliability_threshold_accuracy"])
    print("Phase 7 run complete.", flush=True)
    return df_p7


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Phase 7: Semi-supervised pseudo-labeling & FixMatch.")
    parser.add_argument("--mode", choices=("all", "pseudo", "fixmatch"), default="all")
    parser.add_argument("--plot-only", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()
    if args.plot_only:
        df_all = pd.read_csv(RESULTS_CSV)
        diag_path = RESULTS_DIR / "phase7_pseudo_diagnostic.json"
        diag_s = json.loads(diag_path.read_text(encoding="utf-8")).get("summary_by_rung", {}) if diag_path.exists() else {}
        thresh = json.loads((RESULTS_DIR / "reliability_threshold.json").read_text(encoding="utf-8"))
        plot_phase7_curves(df_all, diag_s, threshold_acc=thresh["reliability_threshold_accuracy"])
        print("Re-rendered Phase 7 figures.")
    else:
        run_phase7(mode=args.mode, resume=not args.no_resume)
