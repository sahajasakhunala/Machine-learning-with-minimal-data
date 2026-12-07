"""Phase 3: Regularization rescue (weight decay, dropout, label smoothing, early stopping on val)."""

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

TECHNIQUE_NAME = "phase3_regularization"
MAX_STEPS = 2500
BATCH_SIZE = 64
LR = 1e-3
EVAL_EVERY = 100
PATIENCE = 6  # 600 steps without val_loss improvement

REG_GRID = (
    {"name": "light", "wd": 1e-4, "dropout": 0.10, "label_smoothing": 0.1},
    {"name": "moderate", "wd": 1e-3, "dropout": 0.25, "label_smoothing": 0.1},
    {"name": "strong", "wd": 1e-2, "dropout": 0.40, "label_smoothing": 0.1},
    {"name": "very_strong", "wd": 1e-2, "dropout": 0.50, "label_smoothing": 0.1},
)


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def evaluate_loader(model: nn.Module, loader: DataLoader, device: torch.device) -> Tuple[float, float, float]:
    """Return (loss, accuracy, macro_f1) using standard unsmoothed CrossEntropyLoss."""
    model.eval()
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    preds: List[np.ndarray] = []
    targets: List[np.ndarray] = []
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            total_loss += float(criterion(logits, y).item()) * len(y)
            preds.append(logits.argmax(dim=1).cpu().numpy())
            targets.append(y.cpu().numpy())
    y_pred = np.concatenate(preds)
    y_true = np.concatenate(targets)
    return (
        total_loss / len(y_true),
        float((y_pred == y_true).mean()),
        float(f1_score(y_true, y_pred, labels=list(range(NUM_CLASSES)), average="macro", zero_division=0)),
    )


def train_early_stopping(
    train_ds: TensorDataset,
    val_loader: DataLoader,
    seed: int,
    wd: float,
    dropout: float,
    label_smoothing: float,
    device: torch.device,
    max_steps: int = MAX_STEPS,
    use_early_stopping: bool = True,
) -> Tuple[SmallCNN, float, float, int, float]:
    """Train SmallCNN up to `max_steps` (with optional early stopping on `val_loss`)."""
    set_global_seed(seed)
    model = SmallCNN(num_classes=NUM_CLASSES, base_channels=32, dropout=dropout).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=wd)

    x_all, y_all = train_ds.tensors
    x_all = x_all.to(device)
    y_all = y_all.to(device)
    n_items = len(x_all)
    gen = torch.Generator().manual_seed(seed)

    best_val_loss = float("inf")
    best_val_acc = 0.0
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0
    steps_used = 0

    t0 = time.perf_counter()
    for step in range(1, max_steps + 1):
        model.train()
        batch_idx = torch.randint(0, n_items, (BATCH_SIZE,), generator=gen)
        optimizer.zero_grad()
        loss = criterion(model(x_all[batch_idx]), y_all[batch_idx])
        loss.backward()
        optimizer.step()
        steps_used = step

        if use_early_stopping and (step % EVAL_EVERY == 0 or step == max_steps):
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
    return model, best_val_loss, best_val_acc, steps_used, elapsed


def upsert_results_csv(new_rows: pd.DataFrame, technique_name: str, csv_path=RESULTS_CSV) -> pd.DataFrame:
    """Idempotently replace rows for `technique_name` in the shared results CSV."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    if csv_path.exists():
        existing = pd.read_csv(csv_path)
        existing = existing[existing["technique"] != technique_name]
        combined = pd.concat([existing, new_rows], ignore_index=True)
    else:
        combined = new_rows.copy()
    combined.to_csv(csv_path, index=False)
    return combined


def plot_phase3_curve(df_all: pd.DataFrame, threshold_acc: float, out_path) -> None:
    """Overlay Phase 3 (+ regularization) against Phase 2 baseline."""
    fig, ax = plt.subplots(figsize=(9.8, 6.0))
    styles = [
        ("phase2_baseline", "Phase 2: Baseline (no reg/aug)", "#1f77b4", "--"),
        ("phase3_regularization", "Phase 3: + Regularization (per-n val tuned)", "#ff7f0e", "-"),
    ]
    tick_vals = None
    for tech, label, color, ls in styles:
        sub = df_all[df_all["technique"] == tech]
        grouped = sub.groupby("n_numeric")["test_accuracy"].agg(["mean", "std"]).reset_index().sort_values("n_numeric")
        x = grouped["n_numeric"].to_numpy()
        y = grouped["mean"].to_numpy()
        y_std = grouped["std"].fillna(0.0).to_numpy()
        tick_vals = grouped["n_numeric"].tolist()
        ax.plot(x, y, marker="o", color=color, linestyle=ls, linewidth=2.3, markersize=6, label=label)
        ax.fill_between(x, np.clip(y - y_std, 0.0, 1.0), np.clip(y + y_std, 0.0, 1.0), color=color, alpha=0.14)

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
        "Phase 3: Regularization Rescue vs. Plain Baseline (5-Class CIFAR-10, 5 Seeds/Rung)\n"
        f"AdamW + Dropout + Label Smoothing (0.1) + Early Stopping (max {MAX_STEPS} steps)  |  90% Threshold = {threshold_acc:.1%}",
        fontsize=10.0,
        fontweight="bold",
        pad=10,
    )
    ax.grid(True, which="both", linestyle=":", alpha=0.45)
    ax.legend(loc="lower right", frameon=True, fontsize=9)

    caption = (
        "Note: Regularization (weight decay, dropout) is tuned per n on the validation slice (seed 0) only.\n"
        "All runs share the 2,500-step max budget (batch=64); best-val-loss checkpoints are evaluated once on the frozen test set."
    )
    fig.text(0.5, 0.012, caption, ha="center", va="bottom", fontsize=8.5, color="#333333")
    plt.tight_layout(rect=[0.0, 0.07, 1.0, 1.0])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def run_phase3(resume: bool = True, use_early_stopping: bool = True, rungs: List[str] | None = None) -> pd.DataFrame:
    """Tune regularization per n on val, run 5 seeds/rung, and save summary + figure."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bundle = build_and_save_splits()
    val_ds = make_normalized_tensor_dataset(bundle, bundle.val_idx)
    test_ds = make_normalized_tensor_dataset(bundle, bundle.test_idx)
    val_loader = DataLoader(val_ds, batch_size=256, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=256, shuffle=False, num_workers=0)

    ckpt_path = RESULTS_DIR / "phase3_checkpoint.csv"
    tuning_path = RESULTS_DIR / "phase3_tuning.json"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    target_rungs = set(str(r) for r in rungs) if rungs else {str(r) for r in N_LADDER}
    completed: Dict[Tuple[str, int], dict] = {}
    if ckpt_path.exists():
        for rec in pd.read_csv(ckpt_path).to_dict("records"):
            rec["n"] = str(rec["n"])
            if resume or rec["n"] not in target_rungs:
                completed[(rec["n"], int(rec["seed"]))] = rec

    best_configs: Dict[str, dict] = {}
    if tuning_path.exists():
        best_configs = json.loads(tuning_path.read_text(encoding="utf-8"))

    rows: List[Dict[str, object]] = []
    for rung in N_LADDER:
        n_key = str(rung)
        n_numeric = TRAIN_POOL_SIZE if rung == "full" else int(rung)

        # Tune per-n regularization on val (seed 0) if not already cached
        if n_key not in best_configs:
            sub_idx0 = get_subset_indices(bundle, n=rung, seed=0)
            train_ds0 = make_normalized_tensor_dataset(bundle, sub_idx0)
            best_cfg = None
            best_loss = float("inf")
            best_acc = -1.0
            for cfg in REG_GRID:
                _, v_loss, v_acc, used, _ = train_early_stopping(
                    train_ds0, val_loader, seed=0,
                    wd=cfg["wd"], dropout=cfg["dropout"], label_smoothing=cfg["label_smoothing"],
                    device=device,
                )
                print(
                    f"  [tune n={n_key:>4} | {cfg['name']:>11}] val_loss={v_loss:.4f}, val_acc={v_acc:.4f}, steps={used}",
                    flush=True,
                )
                if v_loss < best_loss - 1e-5 or (abs(v_loss - best_loss) <= 1e-5 and v_acc > best_acc):
                    best_loss = v_loss
                    best_acc = v_acc
                    best_cfg = dict(cfg)
            best_configs[n_key] = best_cfg
            tuning_path.write_text(json.dumps(best_configs, indent=2), encoding="utf-8")

        cfg = best_configs[n_key]
        rung_accs: List[float] = []
        for seed in DEFAULT_SEEDS:
            key = (n_key, seed)
            if key in completed:
                rec = completed[key]
                rows.append(rec)
                rung_accs.append(float(rec["test_accuracy"]))
                print(f"  [n={n_key:>4}, seed={seed}] (resumed) test_acc={rec['test_accuracy']:.4f}", flush=True)
                continue

            sub_idx = get_subset_indices(bundle, n=rung, seed=seed)
            train_ds = make_normalized_tensor_dataset(bundle, sub_idx)
            model, _, val_acc, steps_used, elapsed = train_early_stopping(
                train_ds, val_loader, seed=seed,
                wd=cfg["wd"], dropout=cfg["dropout"], label_smoothing=cfg["label_smoothing"],
                device=device, use_early_stopping=use_early_stopping,
            )
            _, test_acc, macro_f1 = evaluate_loader(model, test_loader, device)
            rung_accs.append(test_acc)
            ckpt_rule = "best_val_loss" if use_early_stopping else "final_step"
            note = (
                f"cfg={cfg['name']}; wd={cfg['wd']}; drop={cfg['dropout']}; ls={cfg['label_smoothing']}; "
                f"ckpt={ckpt_rule}; steps={steps_used}"
            )
            if n_numeric < NUM_CLASSES:
                note = f"n < C ({n_numeric} < {NUM_CLASSES}); " + note

            rec = {
                "technique": TECHNIQUE_NAME,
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
            rows.append(rec)
            pd.DataFrame(rows).to_csv(ckpt_path, index=False)
            print(
                f"  [n={n_key:>4}, seed={seed}] ({cfg['name']}) test_acc={test_acc:.4f}, val_acc={val_acc:.4f}, steps={steps_used}, time={elapsed:.1f}s",
                flush=True,
            )
        print(
            f"Phase 3 Rung n={n_key:>4}: test_acc = {np.mean(rung_accs):.3f} ± {np.std(rung_accs, ddof=1):.3f} "
            f"[cfg={cfg['name']}]",
            flush=True,
        )

    df_p3 = pd.DataFrame(rows)
    df_p3["n"] = df_p3["n"].astype(str)
    df_all = upsert_results_csv(df_p3, TECHNIQUE_NAME, RESULTS_CSV)

    rung_summary = {}
    for rung in N_LADDER:
        nk = str(rung)
        sub = df_p3[df_p3["n"] == nk]
        rung_summary[nk] = {
            "n_numeric": int(sub["n_numeric"].iloc[0]),
            "selected_config": best_configs[nk],
            "test_accuracy_mean": float(sub["test_accuracy"].mean()),
            "test_accuracy_std": float(sub["test_accuracy"].std(ddof=1)),
            "test_accuracy_min": float(sub["test_accuracy"].min()),
            "test_accuracy_max": float(sub["test_accuracy"].max()),
            "per_seed_test_accuracy": {str(int(s)): float(a) for s, a in zip(sub["seed"], sub["test_accuracy"])},
            "mean_steps_used": float(sub["steps"].mean()),
        }
    (RESULTS_DIR / "phase3_summary.json").write_text(
        json.dumps(
            {
                "technique": TECHNIQUE_NAME,
                "max_steps": MAX_STEPS,
                "checkpoint_policy": "best_val_loss" if use_early_stopping else "final_step",
                "rungs": rung_summary,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    thresh = json.loads((RESULTS_DIR / "reliability_threshold.json").read_text(encoding="utf-8"))
    plot_phase3_curve(df_all, threshold_acc=thresh["reliability_threshold_accuracy"], out_path=FIGURES_DIR / "phase3_regularization_curve.png")
    print("Phase 3 complete.", flush=True)
    return df_p3


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Phase 3: Regularization rescue sweep.")
    parser.add_argument("--plot-only", action="store_true", help="Re-render Phase 3 figure from CSV.")
    parser.add_argument("--no-resume", action="store_true", help="Re-run target rungs from scratch.")
    parser.add_argument("--no-early-stop", action="store_true", help="Run exact MAX_STEPS=2500 without early stopping.")
    parser.add_argument("--rungs", nargs="+", default=None, help="Subset of rungs to re-run (e.g. --rungs 500 full).")
    args = parser.parse_args()
    if args.plot_only:
        df_all = pd.read_csv(RESULTS_CSV)
        thresh = json.loads((RESULTS_DIR / "reliability_threshold.json").read_text(encoding="utf-8"))
        plot_phase3_curve(df_all, threshold_acc=thresh["reliability_threshold_accuracy"], out_path=FIGURES_DIR / "phase3_regularization_curve.png")
        print("Re-rendered Phase 3 figure.")
    else:
        run_phase3(resume=not args.no_resume, use_early_stopping=not args.no_early_stop, rungs=args.rungs)
