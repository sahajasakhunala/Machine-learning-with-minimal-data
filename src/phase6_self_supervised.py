"""Phase 6: Self-supervised pretraining (4-way rotation prediction on the 10k unlabeled pool)."""

from __future__ import annotations

import argparse
import copy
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
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, TensorDataset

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

TECH_SSL_PROBE = "phase6_ssl_probe"
TECH_SSL_FINETUNE = "phase6_ssl_finetune"
FIXED_STEPS = 2500
BATCH_SIZE = 64
PRETEXT_EPOCHS = 40
PRETEXT_BATCH_SIZE = 128


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def pretrain_rotation_encoder(
    unlabeled_ds: TensorDataset,
    device: torch.device,
    epochs: int = PRETEXT_EPOCHS,
    seed: int = 42,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, object]]:
    """Pretrain SmallCNN.features on 4-way rotation prediction using unlabeled pool only (9k train / 1k val)."""
    set_global_seed(seed)
    backbone = SmallCNN(num_classes=NUM_CLASSES, base_channels=32, dropout=0.0).to(device)
    rot_head = nn.Linear(128, 4).to(device)

    optimizer = torch.optim.AdamW(
        list(backbone.features.parameters()) + list(rot_head.parameters()),
        lr=1e-3,
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()

    x_unlabeled = unlabeled_ds.tensors[0]  # labels are -1 and never used
    perm = torch.randperm(len(x_unlabeled), generator=torch.Generator().manual_seed(seed))
    x_pre_train = x_unlabeled[perm[:9000]]
    x_pre_val = x_unlabeled[perm[9000:]]

    loader = DataLoader(TensorDataset(x_pre_train), batch_size=PRETEXT_BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(TensorDataset(x_pre_val), batch_size=256, shuffle=False, num_workers=0)

    t0 = time.perf_counter()
    pretext_steps = 0
    final_train_loss, final_train_acc = 0.0, 0.0
    final_val_loss, final_val_acc = 0.0, 0.0

    for epoch in range(1, epochs + 1):
        backbone.train()
        rot_head.train()
        total_loss = 0.0
        correct = 0
        total = 0
        for (xb,) in loader:
            xb = xb.to(device)
            x_rot = torch.cat(
                [xb, torch.rot90(xb, 1, [2, 3]), torch.rot90(xb, 2, [2, 3]), torch.rot90(xb, 3, [2, 3])],
                dim=0,
            )
            y_rot = torch.cat(
                [torch.full((len(xb),), r, dtype=torch.long, device=device) for r in range(4)],
                dim=0,
            )
            optimizer.zero_grad()
            feats = backbone.features(x_rot).flatten(1)
            logits = rot_head(feats)
            loss = criterion(logits, y_rot)
            loss.backward()
            optimizer.step()
            pretext_steps += 1
            total_loss += float(loss.item()) * len(y_rot)
            correct += int((logits.argmax(dim=1) == y_rot).sum().item())
            total += len(y_rot)
        scheduler.step()
        final_train_loss = total_loss / total
        final_train_acc = correct / total

        if epoch % 10 == 0 or epoch == epochs:
            backbone.eval()
            rot_head.eval()
            v_loss, v_corr, v_tot = 0.0, 0, 0
            with torch.no_grad():
                for (xb,) in val_loader:
                    xb = xb.to(device)
                    x_rot = torch.cat(
                        [xb, torch.rot90(xb, 1, [2, 3]), torch.rot90(xb, 2, [2, 3]), torch.rot90(xb, 3, [2, 3])],
                        dim=0,
                    )
                    y_rot = torch.cat(
                        [torch.full((len(xb),), r, dtype=torch.long, device=device) for r in range(4)],
                        dim=0,
                    )
                    logits = rot_head(backbone.features(x_rot).flatten(1))
                    v_loss += float(criterion(logits, y_rot).item()) * len(y_rot)
                    v_corr += int((logits.argmax(dim=1) == y_rot).sum().item())
                    v_tot += len(y_rot)
            final_val_loss = v_loss / v_tot
            final_val_acc = v_corr / v_tot
            print(
                f"  [Pretext RotNet epoch {epoch:>2}/{epochs}] "
                f"train_loss={final_train_loss:.4f} (acc={final_train_acc:.3f}) | "
                f"unlabeled_val_loss={final_val_loss:.4f} (acc={final_val_acc:.3f})",
                flush=True,
            )
    elapsed = time.perf_counter() - t0
    pretext_info = {
        "pretext_task": "4-way rotation (0/90/180/270)",
        "unlabeled_train_size": len(x_pre_train),
        "unlabeled_val_size": len(x_pre_val),
        "epochs": epochs,
        "pretext_steps": pretext_steps,
        "final_train_loss": round(final_train_loss, 4),
        "final_train_rot_acc": round(final_train_acc, 4),
        "final_unlabeled_val_loss": round(final_val_loss, 4),
        "final_unlabeled_val_rot_acc": round(final_val_acc, 4),
        "pretrain_time_sec": round(elapsed, 2),
    }
    print(f"Pretext pretraining finished in {elapsed:.1f}s ({pretext_steps} steps)", flush=True)
    return copy.deepcopy(backbone.features.state_dict()), pretext_info


@torch.no_grad()
def extract_ssl_features(
    features_state: Dict[str, torch.Tensor],
    tensor_ds: TensorDataset,
    device: torch.device,
) -> torch.Tensor:
    model = SmallCNN(num_classes=NUM_CLASSES, base_channels=32, dropout=0.0).to(device)
    model.features.load_state_dict(features_state)
    model.eval()
    loader = DataLoader(tensor_ds, batch_size=256, shuffle=False, num_workers=0)
    feats = [model.features(xb.to(device)).flatten(1).cpu() for xb, _ in loader]
    return torch.cat(feats, dim=0)


def run_ssl_probe_single(
    x_feats: torch.Tensor,
    y_labels: torch.Tensor,
    val_feats: torch.Tensor,
    val_labels: torch.Tensor,
    test_feats: torch.Tensor,
    test_labels: torch.Tensor,
    seed: int,
    device: torch.device,
) -> Tuple[float, float, float, float]:
    set_global_seed(seed)
    head = nn.Linear(x_feats.shape[1], NUM_CLASSES).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-3)
    criterion = nn.CrossEntropyLoss()

    x_dev, y_dev = x_feats.to(device), y_labels.to(device)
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


def run_ssl_finetune_single(
    features_state: Dict[str, torch.Tensor],
    train_ds: TensorDataset,
    val_loader: DataLoader,
    test_loader: DataLoader,
    seed: int,
    device: torch.device,
) -> Tuple[float, float, float, float]:
    set_global_seed(seed)
    model = SmallCNN(num_classes=NUM_CLASSES, base_channels=32, dropout=0.0).to(device)
    model.features.load_state_dict(copy.deepcopy(features_state))

    optimizer = torch.optim.AdamW(
        [{"params": model.features.parameters(), "lr": 3e-4}, {"params": model.classifier.parameters(), "lr": 1e-3}],
        weight_decay=1e-4,
    )
    warmup_steps = 100

    def _lr_lambda(step_idx: int) -> float:
        if step_idx < warmup_steps:
            return float(step_idx + 1) / float(warmup_steps)
        progress = float(step_idx - warmup_steps) / float(max(1, FIXED_STEPS - warmup_steps))
        return 0.5 * (1.0 + float(np.cos(np.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)
    criterion = nn.CrossEntropyLoss()

    x_dev = train_ds.tensors[0].to(device)
    y_dev = train_ds.tensors[1].to(device)
    n_items = len(x_dev)
    gen = torch.Generator().manual_seed(seed)

    t0 = time.perf_counter()
    model.train()
    for _ in range(FIXED_STEPS):
        idx = torch.randint(0, n_items, (BATCH_SIZE,), generator=gen)
        optimizer.zero_grad()
        loss = criterion(model(x_dev[idx]), y_dev[idx])
        loss.backward()
        optimizer.step()
        scheduler.step()
    elapsed = time.perf_counter() - t0

    val_acc, _ = _eval_model(model, val_loader, device)
    test_acc, macro_f1 = _eval_model(model, test_loader, device)
    return test_acc, macro_f1, val_acc, elapsed


def plot_phase6_curve(df_all: pd.DataFrame, threshold_acc: float, out_path) -> None:
    """Plot Phase 6 (Self-Supervised RotNet) alongside Phase 2 baseline and Phase 5 transfer."""
    fig, ax = plt.subplots(figsize=(10.2, 6.2))
    styles = [
        ("phase2_baseline", "Phase 2: Baseline (SmallCNN scratch)", "#1f77b4", "--"),
        (TECH_SSL_PROBE, "Phase 6a: SSL RotNet Probe (10k unlabeled)", "#17becf", "-."),
        (TECH_SSL_FINETUNE, "Phase 6b: SSL RotNet Fine-Tune (10k unlabeled)", "#e377c2", "-"),
        ("phase5_linear_probe", "Phase 5a: ImageNet ResNet-18 Probe", "#d62728", ":"),
        ("phase5_finetune", "Phase 5b: ImageNet ResNet-18 Fine-Tune", "#8c564b", ":"),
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
        ax.plot(x, y, marker="o", color=color, linestyle=ls, linewidth=2.2, markersize=5.0, label=label)
        ax.fill_between(x, np.clip(y - y_std, 0.0, 1.0), np.clip(y + y_std, 0.0, 1.0), color=color, alpha=0.10)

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
        "Phase 6: Self-Supervised Pretraining (RotNet on 10k Unlabeled) vs. Scratch & ImageNet Transfer\n"
        f"Same SmallCNN Architecture ({FIXED_STEPS} fixed steps, final-step eval)  |  90% Threshold = {threshold_acc:.1%}",
        fontsize=10.0,
        fontweight="bold",
        pad=10,
    )
    ax.grid(True, which="both", linestyle=":", alpha=0.45)
    ax.legend(loc="lower right", frameon=True, fontsize=8.3)

    caption = (
        "Note: Phase 6 pretrains SmallCNN via 4-way rotation prediction on the 10,000-image unlabeled pool (labels hidden),\n"
        "isolating pure in-domain unlabeled pretraining against Phase 2 (scratch) and Phase 5 (ImageNet transfer)."
    )
    fig.text(0.5, 0.012, caption, ha="center", va="bottom", fontsize=8.5, color="#333333")
    plt.tight_layout(rect=[0.0, 0.07, 1.0, 1.0])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def run_phase6(resume: bool = True) -> pd.DataFrame:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Phase 6 on device={device}", flush=True)
    bundle = build_and_save_splits()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    encoder_path = RESULTS_DIR / "phase6_rotnet_encoder.pt"
    pretext_log_path = RESULTS_DIR / "phase6_pretext_log.json"
    if resume and encoder_path.exists() and pretext_log_path.exists():
        features_state = torch.load(encoder_path, map_location="cpu", weights_only=True)
        pretext_info = json.loads(pretext_log_path.read_text(encoding="utf-8"))
        print(f"Loaded pretrained RotNet encoder from {encoder_path}", flush=True)
    else:
        unlabeled_ds = make_normalized_tensor_dataset(bundle, bundle.unlabeled_idx, hide_labels=True)
        features_state, pretext_info = pretrain_rotation_encoder(unlabeled_ds, device=device)
        torch.save(features_state, encoder_path)
        pretext_log_path.write_text(json.dumps(pretext_info, indent=2), encoding="utf-8")
        print(f"Saved pretrained RotNet encoder to {encoder_path}", flush=True)

    # Precondition: encoder must beat 25% 4-class chance substantially on held-out unlabeled val
    val_rot_acc = float(pretext_info["final_unlabeled_val_rot_acc"])
    if val_rot_acc < 0.50:
        raise RuntimeError(
            f"Pretext precondition failed: held-out unlabeled rot_acc={val_rot_acc:.3f} < 0.50 "
            "(near 25% chance). Stopping before downstream runs."
        )
    print(f"[Precondition PASSED] Held-out unlabeled rot_acc={val_rot_acc:.3f} >= 0.50", flush=True)

    pool_ds = make_normalized_tensor_dataset(bundle, bundle.train_pool_idx)
    val_ds = make_normalized_tensor_dataset(bundle, bundle.val_idx)
    test_ds = make_normalized_tensor_dataset(bundle, bundle.test_idx)
    val_loader = DataLoader(val_ds, batch_size=256, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=256, shuffle=False, num_workers=0)

    pool_feats = extract_ssl_features(features_state, pool_ds, device=device)
    val_feats = extract_ssl_features(features_state, val_ds, device=device)
    test_feats = extract_ssl_features(features_state, test_ds, device=device)
    pool_idx_to_pos = {int(idx): pos for pos, idx in enumerate(bundle.train_pool_idx.tolist())}
    val_labels = val_ds.tensors[1]
    test_labels = test_ds.tensors[1]

    ckpt_path = RESULTS_DIR / "phase6_checkpoint.csv"
    completed: Dict[Tuple[str, str, int], dict] = {}
    if resume and ckpt_path.exists():
        for rec in pd.read_csv(ckpt_path).to_dict("records"):
            rec["n"] = str(rec["n"])
            completed[(str(rec["technique"]), rec["n"], int(rec["seed"]))] = rec

    all_rows: List[Dict[str, object]] = []

    print("=== Running Phase 6a (phase6_ssl_probe) ===", flush=True)
    for rung in N_LADDER:
        nk = str(rung)
        n_numeric = TRAIN_POOL_SIZE if rung == "full" else int(rung)
        rung_accs: List[float] = []
        for seed in DEFAULT_SEEDS:
            key = (TECH_SSL_PROBE, nk, seed)
            if key in completed:
                rec = completed[key]
                all_rows.append(rec)
                rung_accs.append(float(rec["test_accuracy"]))
                continue
            sub_idx = get_subset_indices(bundle, n=rung, seed=seed)
            pos = [pool_idx_to_pos[int(i)] for i in sub_idx]
            y_l = torch.from_numpy(bundle.labels[sub_idx].astype(np.int64))
            test_acc, macro_f1, val_acc, elapsed = run_ssl_probe_single(
                pool_feats[pos], y_l, val_feats, val_labels, test_feats, test_labels, seed=seed, device=device
            )
            rung_accs.append(test_acc)
            rec = {
                "technique": TECH_SSL_PROBE,
                "n": nk,
                "n_numeric": n_numeric,
                "seed": seed,
                "steps": FIXED_STEPS,
                "test_accuracy": test_acc,
                "macro_f1": macro_f1,
                "val_accuracy": val_acc,
                "train_time_sec": round(elapsed, 3),
                "notes": f"rotnet_ssl_probe; res=32; no_aug; ckpt=final_step; steps={FIXED_STEPS}",
            }
            all_rows.append(rec)
            pd.DataFrame(all_rows).to_csv(ckpt_path, index=False)
        print(f"  ssl_probe n={nk:>4}: test_acc = {np.mean(rung_accs):.3f} ± {np.std(rung_accs, ddof=1):.3f}", flush=True)

    print("=== Running Phase 6b (phase6_ssl_finetune) ===", flush=True)
    for rung in N_LADDER:
        nk = str(rung)
        n_numeric = TRAIN_POOL_SIZE if rung == "full" else int(rung)
        rung_accs = []
        for seed in DEFAULT_SEEDS:
            key = (TECH_SSL_FINETUNE, nk, seed)
            if key in completed:
                rec = completed[key]
                all_rows.append(rec)
                rung_accs.append(float(rec["test_accuracy"]))
                continue
            sub_idx = get_subset_indices(bundle, n=rung, seed=seed)
            train_ds = make_normalized_tensor_dataset(bundle, sub_idx)
            test_acc, macro_f1, val_acc, elapsed = run_ssl_finetune_single(
                features_state, train_ds, val_loader, test_loader, seed=seed, device=device
            )
            rung_accs.append(test_acc)
            rec = {
                "technique": TECH_SSL_FINETUNE,
                "n": nk,
                "n_numeric": n_numeric,
                "seed": seed,
                "steps": FIXED_STEPS,
                "test_accuracy": test_acc,
                "macro_f1": macro_f1,
                "val_accuracy": val_acc,
                "train_time_sec": round(elapsed, 3),
                "notes": f"rotnet_ssl_finetune; res=32; no_aug; ckpt=final_step; steps={FIXED_STEPS}",
            }
            all_rows.append(rec)
            pd.DataFrame(all_rows).to_csv(ckpt_path, index=False)
        print(f"  ssl_finetune n={nk:>4}: test_acc = {np.mean(rung_accs):.3f} ± {np.std(rung_accs, ddof=1):.3f}", flush=True)

    df_p6 = pd.DataFrame(all_rows)
    df_p6["n"] = df_p6["n"].astype(str)
    for tech in (TECH_SSL_PROBE, TECH_SSL_FINETUNE):
        df_all = upsert_results_csv(df_p6[df_p6["technique"] == tech], tech, RESULTS_CSV)

    summary = {
        "pretext_info": pretext_info,
        "compute_budget_note": f"{pretext_info['pretext_steps']} unlabeled pretext steps + {FIXED_STEPS} downstream steps vs. {FIXED_STEPS} scratch steps (Phase 2)",
        "pretraining_seed_caveat": "All 5 downstream seeds share 1 pretrained RotNet encoder (seed=42); reported std reflects downstream subset/init variance only and understates total uncertainty.",
        "steps": FIXED_STEPS,
        "checkpoint_policy": "final_step",
        "variants": {},
    }
    for tech in (TECH_SSL_PROBE, TECH_SSL_FINETUNE):
        sub_t = df_p6[df_p6["technique"] == tech]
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
    (RESULTS_DIR / "phase6_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    thresh = json.loads((RESULTS_DIR / "reliability_threshold.json").read_text(encoding="utf-8"))
    plot_phase6_curve(df_all, threshold_acc=thresh["reliability_threshold_accuracy"], out_path=FIGURES_DIR / "phase6_ssl_curve.png")
    print("Phase 6 complete.", flush=True)
    return df_p6


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Phase 6: Self-supervised RotNet pretraining sweep.")
    parser.add_argument("--plot-only", action="store_true", help="Re-render Phase 6 figure from CSV.")
    parser.add_argument("--no-resume", action="store_true", help="Re-run from scratch.")
    args = parser.parse_args()
    if args.plot_only:
        df_all = pd.read_csv(RESULTS_CSV)
        thresh = json.loads((RESULTS_DIR / "reliability_threshold.json").read_text(encoding="utf-8"))
        plot_phase6_curve(df_all, threshold_acc=thresh["reliability_threshold_accuracy"], out_path=FIGURES_DIR / "phase6_ssl_curve.png")
        print("Re-rendered Phase 6 figure.")
    else:
        run_phase6(resume=not args.no_resume)
