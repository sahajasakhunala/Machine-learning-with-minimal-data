"""Phase 4: Data augmentation rescue (light vs. strong augmentation on top of Phase 3 regularization)."""

from __future__ import annotations

import argparse
import copy
import json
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
from src.phase3_regularization import (
    BATCH_SIZE,
    EVAL_EVERY,
    LR,
    MAX_STEPS,
    PATIENCE,
    evaluate_loader,
    set_global_seed,
    upsert_results_csv,
)

TECH_LIGHT = "phase4_aug_light"
TECH_STRONG = "phase4_aug_strong"


def _make_raw_float_tensors(bundle, indices: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return images in [0, 1] float32 (N, 3, 32, 32) and int64 labels for fast tensor augmentation."""
    imgs = bundle.images[indices].astype(np.float32) / 255.0
    x = torch.from_numpy(np.transpose(imgs, (0, 3, 1, 2)).copy())
    y = torch.from_numpy(bundle.labels[indices].astype(np.int64))
    return x, y


def _augment_light(xb: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    """Fast batch-level RandomCrop(32, pad=4, reflect) + RandomHorizontalFlip + train_pool normalize."""
    b, c, h, w = xb.shape
    padded = F.pad(xb, (4, 4, 4, 4), mode="reflect")
    top = torch.randint(0, 9, (b,))
    left = torch.randint(0, 9, (b,))
    cropped = torch.stack([padded[i, :, top[i] : top[i] + h, left[i] : left[i] + w] for i in range(b)], dim=0)
    flip_mask = torch.rand(b) < 0.5
    cropped[flip_mask] = torch.flip(cropped[flip_mask], dims=[3])
    return (cropped - mean) / std


def _augment_strong(xb: torch.Tensor, yb: torch.Tensor, mean: torch.Tensor, std: torch.Tensor, num_classes: int = NUM_CLASSES):
    """Light aug + brightness/contrast jitter + Cutout (RandomErasing) + Mixup (alpha=0.4)."""
    b, c, h, w = xb.shape
    padded = F.pad(xb, (4, 4, 4, 4), mode="reflect")
    top = torch.randint(0, 9, (b,))
    left = torch.randint(0, 9, (b,))
    out = torch.stack([padded[i, :, top[i] : top[i] + h, left[i] : left[i] + w] for i in range(b)], dim=0)
    flip_mask = torch.rand(b) < 0.5
    out[flip_mask] = torch.flip(out[flip_mask], dims=[3])

    # Fast tensor brightness & contrast jitter
    bright = 1.0 + (torch.rand(b, 1, 1, 1) - 0.5) * 0.5  # [0.75, 1.25]
    contrast = 1.0 + (torch.rand(b, 1, 1, 1) - 0.5) * 0.5
    img_mean = out.mean(dim=(2, 3), keepdim=True)
    out = torch.clamp((out - img_mean) * contrast + img_mean * bright, 0.0, 1.0)

    # Cutout (8x8 to 14x14 random patch zeroing, p=0.5)
    erase_mask = torch.rand(b) < 0.5
    for i in range(b):
        if erase_mask[i]:
            eh = int(torch.randint(8, 15, (1,)).item())
            ew = int(torch.randint(8, 15, (1,)).item())
            ey = int(torch.randint(0, h - eh + 1, (1,)).item())
            ex = int(torch.randint(0, w - ew + 1, (1,)).item())
            out[i, :, ey : ey + eh, ex : ex + ew] = 0.0

    out = (out - mean) / std

    # Mixup (alpha=0.4)
    lam = float(np.random.beta(0.4, 0.4))
    perm = torch.randperm(b)
    mixed_x = lam * out + (1.0 - lam) * out[perm]
    y_onehot = F.one_hot(yb, num_classes=num_classes).float()
    mixed_y = lam * y_onehot + (1.0 - lam) * y_onehot[perm]
    return mixed_x, mixed_y


def train_augmented_run(
    x_raw: torch.Tensor,
    y_raw: torch.Tensor,
    mean_t: torch.Tensor,
    std_t: torch.Tensor,
    val_loader: DataLoader,
    seed: int,
    reg_cfg: dict,
    mode: str,
    device: torch.device,
    use_early_stopping: bool = True,
) -> Tuple[SmallCNN, float, int, float]:
    """Train SmallCNN with light or strong augmentation + Phase 3 per-n regularization & early stopping."""
    set_global_seed(seed)
    model = SmallCNN(num_classes=NUM_CLASSES, base_channels=32, dropout=reg_cfg["dropout"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=reg_cfg["wd"])
    ls = float(reg_cfg["label_smoothing"])
    ce_loss = nn.CrossEntropyLoss(label_smoothing=ls)

    n_items = len(x_raw)
    gen = torch.Generator().manual_seed(seed)

    best_val_loss = float("inf")
    best_val_acc = 0.0
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0
    steps_used = 0

    t0 = time.perf_counter()
    for step in range(1, MAX_STEPS + 1):
        model.train()
        batch_idx = torch.randint(0, n_items, (BATCH_SIZE,), generator=gen)
        xb_raw = x_raw[batch_idx]
        yb = y_raw[batch_idx]

        optimizer.zero_grad()
        if mode == "light":
            xb = _augment_light(xb_raw, mean_t, std_t).to(device)
            loss = ce_loss(model(xb), yb.to(device))
        else:
            xb, yb_soft = _augment_strong(xb_raw, yb, mean_t, std_t)
            xb, yb_soft = xb.to(device), yb_soft.to(device)
            # Apply label smoothing to soft mixup targets
            yb_smooth = yb_soft * (1.0 - ls) + ls / NUM_CLASSES
            log_probs = F.log_softmax(model(xb), dim=1)
            loss = -(yb_smooth * log_probs).sum(dim=1).mean()

        loss.backward()
        optimizer.step()
        steps_used = step

        if use_early_stopping and (step % EVAL_EVERY == 0 or step == MAX_STEPS):
            val_loss, val_acc, _ = evaluate_loader(model, val_loader, device)
            if val_loss < best_val_loss - 1e-4:
                best_val_loss = val_loss
                best_val_acc = val_acc
                best_state = copy.deepcopy(model.state_dict())
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= PATIENCE:
                    break
    elapsed = time.perf_counter() - t0
    if use_early_stopping:
        model.load_state_dict(best_state)
    else:
        _, best_val_acc, _ = evaluate_loader(model, val_loader, device)
    return model, best_val_acc, steps_used, elapsed


def plot_phase4_curve(df_all: pd.DataFrame, threshold_acc: float, out_path) -> None:
    """Plot Phase 4 (light vs strong aug) overlaid on Phases 2 and 3."""
    fig, ax = plt.subplots(figsize=(10.0, 6.2))
    styles = [
        ("phase2_baseline", "Phase 2: Baseline (no reg/aug)", "#1f77b4", "--"),
        ("phase3_regularization", "Phase 3: + Regularization", "#ff7f0e", "-."),
        (TECH_LIGHT, "Phase 4a: + Light Aug (Crop + Flip)", "#2ca02c", "-"),
        (TECH_STRONG, "Phase 4b: + Strong Aug (Jitter + Cutout + Mixup)", "#9467bd", "-"),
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
    ax.axhline(threshold_acc, color="#d62728", linestyle="--", linewidth=1.7, label=f"90% baseline threshold ({threshold_acc:.1%})")

    ax.set_xscale("log")
    tick_labels = ["full\n(11k)" if v == TRAIN_POOL_SIZE else str(int(v)) for v in tick_vals]
    ax.set_xticks(tick_vals)
    ax.set_xticklabels(tick_labels)
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel("Labeled Training Set Size n (log scale; 'full' plotted at n=11,000)")
    ax.set_ylabel("Frozen Test Set Accuracy")
    ax.set_title(
        "Phase 4: Light vs. Strong Data Augmentation (5-Class CIFAR-10, 5 Seeds/Rung)\n"
        f"Layered on Phase 3 Regularization (max {MAX_STEPS} steps)  |  90% Threshold = {threshold_acc:.1%}",
        fontsize=10.2,
        fontweight="bold",
        pad=10,
    )
    ax.grid(True, which="both", linestyle=":", alpha=0.45)
    ax.legend(loc="lower right", frameon=True, fontsize=8.5)

    caption = (
        "Note: Light augmentation (random crop + horizontal flip) vs. Strong augmentation (+ color jitter + Cutout + Mixup).\n"
        "Aggressive augmentation on tiny subsets (n <= 10) can over-distort scarce examples, while helping mid-to-large n."
    )
    fig.text(0.5, 0.012, caption, ha="center", va="bottom", fontsize=8.5, color="#333333")
    plt.tight_layout(rect=[0.0, 0.07, 1.0, 1.0])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def run_phase4(resume: bool = True, use_early_stopping: bool = True, rungs: List[str] | None = None) -> pd.DataFrame:
    """Run Phase 4 light & strong augmentation sweeps using Phase 3 per-n regularization."""
    p3_summary_path = RESULTS_DIR / "phase3_summary.json"
    if not p3_summary_path.exists():
        raise FileNotFoundError("Phase 3 must complete before Phase 4 (results/phase3_summary.json missing).")
    p3_summary = json.loads(p3_summary_path.read_text(encoding="utf-8"))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bundle = build_and_save_splits()
    val_ds = make_normalized_tensor_dataset(bundle, bundle.val_idx)
    test_ds = make_normalized_tensor_dataset(bundle, bundle.test_idx)
    val_loader = DataLoader(val_ds, batch_size=256, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=256, shuffle=False, num_workers=0)

    mean_t = torch.tensor(bundle.channel_mean, dtype=torch.float32).view(1, 3, 1, 1)
    std_t = torch.tensor(bundle.channel_std, dtype=torch.float32).view(1, 3, 1, 1)

    target_rungs = set(str(r) for r in rungs) if rungs else {str(r) for r in N_LADDER}
    ckpt_path = RESULTS_DIR / "phase4_checkpoint.csv"
    completed: Dict[Tuple[str, str, int], dict] = {}
    if ckpt_path.exists():
        for rec in pd.read_csv(ckpt_path).to_dict("records"):
            rec["n"] = str(rec["n"])
            if resume or rec["n"] not in target_rungs:
                completed[(str(rec["technique"]), rec["n"], int(rec["seed"]))] = rec

    all_rows: List[Dict[str, object]] = []
    for mode, tech_name in [("light", TECH_LIGHT), ("strong", TECH_STRONG)]:
        print(f"=== Running Phase 4 ({tech_name}) ===", flush=True)
        for rung in N_LADDER:
            n_key = str(rung)
            n_numeric = TRAIN_POOL_SIZE if rung == "full" else int(rung)
            reg_cfg = p3_summary["rungs"][n_key]["selected_config"]
            rung_accs: List[float] = []

            for seed in DEFAULT_SEEDS:
                key = (tech_name, n_key, seed)
                if key in completed:
                    rec = completed[key]
                    all_rows.append(rec)
                    rung_accs.append(float(rec["test_accuracy"]))
                    print(f"  [{tech_name} n={n_key:>4}, seed={seed}] (resumed) test_acc={rec['test_accuracy']:.4f}", flush=True)
                    continue

                sub_idx = get_subset_indices(bundle, n=rung, seed=seed)
                x_raw, y_raw = _make_raw_float_tensors(bundle, sub_idx)
                model, val_acc, steps_used, elapsed = train_augmented_run(
                    x_raw, y_raw, mean_t, std_t, val_loader, seed=seed, reg_cfg=reg_cfg,
                    mode=mode, device=device, use_early_stopping=use_early_stopping,
                )
                _, test_acc, macro_f1 = evaluate_loader(model, test_loader, device)
                rung_accs.append(test_acc)
                ckpt_rule = "best_val_loss" if use_early_stopping else "final_step"
                note = f"aug={mode}; reg={reg_cfg['name']}; ckpt={ckpt_rule}; steps={steps_used}"
                if n_numeric < NUM_CLASSES:
                    note = f"n < C ({n_numeric} < {NUM_CLASSES}); " + note

                rec = {
                    "technique": tech_name,
                    "n": n_key,
                    "n_numeric": n_numeric,
                    "seed": seed,
                    "steps": steps_used,
                    "test_accuracy": test_acc,
                    "macro_f1": macro_f1,
                    "val_accuracy": val_acc,
                    "train_time_sec": round(elapsed, 3),
                    "notes": note,
                }
                all_rows.append(rec)
                pd.DataFrame(all_rows).to_csv(ckpt_path, index=False)
                print(
                    f"  [{tech_name} n={n_key:>4}, seed={seed}] test_acc={test_acc:.4f}, val_acc={val_acc:.4f}, steps={steps_used}, time={elapsed:.1f}s",
                    flush=True,
                )
            print(
                f"{tech_name} Rung n={n_key:>4}: test_acc = {np.mean(rung_accs):.3f} ± {np.std(rung_accs, ddof=1):.3f}",
                flush=True,
            )

    df_p4 = pd.DataFrame(all_rows)
    df_p4["n"] = df_p4["n"].astype(str)
    for tech_name in (TECH_LIGHT, TECH_STRONG):
        df_all = upsert_results_csv(df_p4[df_p4["technique"] == tech_name], tech_name, RESULTS_CSV)

    summary = {
        "max_steps": MAX_STEPS,
        "checkpoint_policy": "best_val_loss" if use_early_stopping else "final_step",
        "variants": {},
    }
    for tech_name in (TECH_LIGHT, TECH_STRONG):
        sub_t = df_p4[df_p4["technique"] == tech_name]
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
                "mean_steps_used": float(sub["steps"].mean()),
            }
        summary["variants"][tech_name] = rungs_out
    (RESULTS_DIR / "phase4_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    thresh = json.loads((RESULTS_DIR / "reliability_threshold.json").read_text(encoding="utf-8"))
    plot_phase4_curve(df_all, threshold_acc=thresh["reliability_threshold_accuracy"], out_path=FIGURES_DIR / "phase4_augmentation_curve.png")
    print("Phase 4 complete.", flush=True)
    return df_p4


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Phase 4: Light vs. strong data augmentation sweep.")
    parser.add_argument("--plot-only", action="store_true", help="Re-render Phase 4 figure from CSV.")
    parser.add_argument("--no-resume", action="store_true", help="Re-run target rungs from scratch.")
    parser.add_argument("--no-early-stop", action="store_true", help="Run exact MAX_STEPS=2500 without early stopping.")
    parser.add_argument("--rungs", nargs="+", default=None, help="Subset of rungs to re-run (e.g. --rungs 500 full).")
    args = parser.parse_args()
    if args.plot_only:
        df_all = pd.read_csv(RESULTS_CSV)
        thresh = json.loads((RESULTS_DIR / "reliability_threshold.json").read_text(encoding="utf-8"))
        plot_phase4_curve(df_all, threshold_acc=thresh["reliability_threshold_accuracy"], out_path=FIGURES_DIR / "phase4_augmentation_curve.png")
        print("Re-rendered Phase 4 figure.")
    else:
        run_phase4(resume=not args.no_resume, use_early_stopping=not args.no_early_stop, rungs=args.rungs)
