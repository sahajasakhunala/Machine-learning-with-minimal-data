"""Phase 2: Plain supervised baseline learning curve with fixed gradient-step budget."""

from __future__ import annotations

import argparse
import json
import random
import time
from typing import Dict, List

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
    RELIABILITY_FRACTION,
    RESULTS_CSV,
    RESULTS_DIR,
    TRAIN_POOL_SIZE,
)
from src.data_pipeline import build_and_save_splits, get_subset_indices, make_normalized_tensor_dataset
from src.models import SmallCNN

TECHNIQUE_NAME = "phase2_baseline"
FIXED_STEPS = 2500
FIXED_BATCH_SIZE = 64
FIXED_LR = 1e-3
FIXED_WEIGHT_DECAY = 0.0


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _evaluate_metrics(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[float, float]:
    """Return (accuracy, macro_f1) on `loader`."""
    model.eval()
    preds: List[np.ndarray] = []
    targets: List[np.ndarray] = []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            logits = model(x)
            preds.append(logits.argmax(dim=1).cpu().numpy())
            targets.append(y.numpy())
    y_pred = np.concatenate(preds)
    y_true = np.concatenate(targets)
    acc = float((y_pred == y_true).mean())
    macro_f1 = float(f1_score(y_true, y_pred, labels=list(range(NUM_CLASSES)), average="macro", zero_division=0))
    return acc, macro_f1


def _rung_note(n_val: int, steps: int = FIXED_STEPS) -> str:
    if n_val < NUM_CLASSES:
        return f"steps={steps}; n < C ({n_val} < {NUM_CLASSES}): missing-class ceiling {n_val / NUM_CLASSES:.0%}"
    return f"steps={steps}; batch={FIXED_BATCH_SIZE}; no_aug; no_reg"


def train_single_run(
    train_ds: TensorDataset,
    val_loader: DataLoader,
    test_loader: DataLoader,
    seed: int,
    device: torch.device,
    steps: int = FIXED_STEPS,
) -> tuple[float, float, float, float]:
    """Train one SmallCNN run for exactly `steps` gradient updates and return (test_acc, macro_f1, val_acc, elapsed)."""
    set_global_seed(seed)
    model = SmallCNN(num_classes=NUM_CLASSES, base_channels=32, dropout=0.0).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=FIXED_LR, weight_decay=FIXED_WEIGHT_DECAY)

    x_all, y_all = train_ds.tensors
    x_all = x_all.to(device)
    y_all = y_all.to(device)
    n_items = len(x_all)
    gen = torch.Generator().manual_seed(seed)

    t0 = time.perf_counter()
    model.train()
    for _ in range(steps):
        # Sample minibatch with replacement so every rung receives identical step count
        batch_idx = torch.randint(0, n_items, (FIXED_BATCH_SIZE,), generator=gen)
        xb = x_all[batch_idx]
        yb = y_all[batch_idx]
        optimizer.zero_grad()
        loss = criterion(model(xb), yb)
        loss.backward()
        optimizer.step()
    elapsed = time.perf_counter() - t0

    val_acc, _ = _evaluate_metrics(model, val_loader, device)
    test_acc, macro_f1 = _evaluate_metrics(model, test_loader, device)
    return test_acc, macro_f1, val_acc, elapsed


def upsert_results_csv(new_rows: pd.DataFrame, csv_path=RESULTS_CSV) -> pd.DataFrame:
    """Upsert rows for `(TECHNIQUE_NAME, n, seed)` into the shared experiment results CSV."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    if csv_path.exists():
        existing = pd.read_csv(csv_path)
        existing["n"] = existing["n"].astype(str)
        new_keys = set(zip(new_rows["technique"], new_rows["n"].astype(str), new_rows["seed"].astype(int)))
        keep_mask = [
            (t, str(n), int(s)) not in new_keys
            for t, n, s in zip(existing["technique"], existing["n"], existing["seed"])
        ]
        combined = pd.concat([existing[keep_mask], new_rows], ignore_index=True)
    else:
        combined = new_rows.copy()
    combined.to_csv(csv_path, index=False)
    return combined


def plot_phase2_curve(df_phase2: pd.DataFrame, threshold_acc: float, out_path) -> None:
    """Plot Phase 2 baseline learning curve (log-x n, mean +/- std, min/max at n<=10, threshold)."""
    grouped = (
        df_phase2.groupby("n_numeric")["test_accuracy"]
        .agg(["mean", "std", "min", "max"])
        .reset_index()
        .sort_values("n_numeric")
    )

    fig, ax = plt.subplots(figsize=(9.8, 6.0))
    x = grouped["n_numeric"].to_numpy()
    y = grouped["mean"].to_numpy()
    y_std = grouped["std"].fillna(0.0).to_numpy()

    ax.plot(x, y, marker="o", color="#1f77b4", linewidth=2.4, markersize=6, label="Phase 2 Baseline (SmallCNN, mean ± std)")
    ax.fill_between(x, np.clip(y - y_std, 0.0, 1.0), np.clip(y + y_std, 0.0, 1.0), color="#1f77b4", alpha=0.18)

    tiny = grouped[grouped["n_numeric"] <= 10]
    ax.vlines(tiny["n_numeric"], tiny["min"], tiny["max"], color="#1f77b4", alpha=0.55, linewidth=1.6, label="Min–max range (n ≤ 10)")

    ax.axhline(1.0 / NUM_CLASSES, color="#7f7f7f", linestyle=":", linewidth=1.4, label=f"5-class chance / n=1 ceiling ({1/NUM_CLASSES:.0%})")
    ax.axhline(threshold_acc, color="#d62728", linestyle="--", linewidth=1.8, label=f"90% full-data threshold ({threshold_acc:.1%})")

    for n_tiny, ceiling in [(1, 0.20), (2, 0.40)]:
        row = grouped[grouped["n_numeric"] == n_tiny].iloc[0]
        ax.annotate(
            f"n={n_tiny} (≤{ceiling:.0%} ceil)",
            xy=(n_tiny, row["mean"]),
            xytext=(n_tiny * 1.15, max(0.08, row["mean"] - 0.11 if n_tiny == 2 else row["mean"] + 0.08)),
            fontsize=8.5,
            color="#444444",
            arrowprops=dict(arrowstyle="->", color="#888888", lw=0.8),
        )

    ax.set_xscale("log")
    tick_vals = grouped["n_numeric"].tolist()
    tick_labels = ["full\n(11k)" if v == TRAIN_POOL_SIZE else str(int(v)) for v in tick_vals]
    ax.set_xticks(tick_vals)
    ax.set_xticklabels(tick_labels)
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel("Labeled Training Set Size n (log scale; 'full' plotted at n=11,000)")
    ax.set_ylabel("Frozen Test Set Accuracy")
    ax.set_title(
        "Phase 2: Plain Supervised Baseline Learning Curve (5-Class CIFAR-10, 5 Seeds/Rung)\n"
        f"Uniform SmallCNN ({FIXED_STEPS} steps, batch={FIXED_BATCH_SIZE}, Adam lr=1e-3, no aug/reg)  |  90% Threshold = {threshold_acc:.1%}",
        fontsize=10.2,
        fontweight="bold",
        pad=10,
    )
    ax.grid(True, which="both", linestyle=":", alpha=0.45)
    ax.legend(loc="lower right", frameon=True, fontsize=9)

    caption = (
        "Note: Every (n, seed) run uses an identical 2,500-step optimizer budget (minibatches of 64 sampled with replacement).\n"
        "The 20% 5-class chance line equals the theoretical accuracy ceiling at n=1 (1 class); n=2 is capped at 40% (2 classes)."
    )
    fig.text(0.5, 0.012, caption, ha="center", va="bottom", fontsize=8.5, color="#333333")
    plt.tight_layout(rect=[0.0, 0.07, 1.0, 1.0])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def benchmark_one_run(steps: int = FIXED_STEPS) -> None:
    """Measure CPU wall-clock time for a single `steps`-step run before launching all 50."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bundle = build_and_save_splits()
    val_ds = make_normalized_tensor_dataset(bundle, bundle.val_idx)
    test_ds = make_normalized_tensor_dataset(bundle, bundle.test_idx)
    val_loader = DataLoader(val_ds, batch_size=256, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=256, shuffle=False, num_workers=0)

    sub_idx = get_subset_indices(bundle, n="full", seed=0)
    train_ds = make_normalized_tensor_dataset(bundle, sub_idx)
    t_start = time.perf_counter()
    test_acc, macro_f1, val_acc, train_sec = train_single_run(
        train_ds, val_loader, test_loader, seed=0, device=device, steps=steps
    )
    total_sec = time.perf_counter() - t_start
    print(
        f"Benchmark (1 run, n=full, steps={steps}, device={device}): "
        f"train={train_sec:.2f}s, total_with_eval={total_sec:.2f}s | "
        f"val_acc={val_acc:.4f}, test_acc={test_acc:.4f}, macro_f1={macro_f1:.4f} | "
        f"est_50_runs={50 * total_sec / 60:.1f} min",
        flush=True,
    )


def run_phase2(steps: int = FIXED_STEPS, overwrite_threshold: bool = False, resume: bool = True) -> pd.DataFrame:
    """Execute the full Phase 2 sweep, lock the 90% threshold (write-once), and save CSV/JSON/figure."""
    thresh_path = RESULTS_DIR / "reliability_threshold.json"
    if thresh_path.exists() and not overwrite_threshold:
        raise FileExistsError(
            f"{thresh_path} already exists. Refusing to silently overwrite locked threshold without --overwrite-threshold."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bundle = build_and_save_splits()

    val_ds = make_normalized_tensor_dataset(bundle, bundle.val_idx)
    test_ds = make_normalized_tensor_dataset(bundle, bundle.test_idx)
    val_loader = DataLoader(val_ds, batch_size=256, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=256, shuffle=False, num_workers=0)

    ckpt_path = RESULTS_DIR / "phase2_checkpoint.csv"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    completed: Dict[tuple[str, int], dict] = {}
    if not resume:
        completed = {}
    if ckpt_path.exists() and resume:
        prev_df = pd.read_csv(ckpt_path)
        if "steps" in prev_df.columns:
            prev_df = prev_df[prev_df["steps"] == steps]
            for rec in prev_df.to_dict("records"):
                completed[(str(rec["n"]), int(rec["seed"]))] = rec

    rows: List[Dict[str, object]] = []
    for rung in N_LADDER:
        n_numeric = TRAIN_POOL_SIZE if rung == "full" else int(rung)
        rung_accs: List[float] = []
        for seed in DEFAULT_SEEDS:
            key = (str(rung), seed)
            if key in completed:
                rec = completed[key]
                rows.append(rec)
                rung_accs.append(float(rec["test_accuracy"]))
                print(
                    f"  [n={str(rung):>4}, seed={seed}] (resumed) test_acc={rec['test_accuracy']:.4f}, val_acc={rec['val_accuracy']:.4f}",
                    flush=True,
                )
                continue

            sub_idx = get_subset_indices(bundle, n=rung, seed=seed)
            train_ds = make_normalized_tensor_dataset(bundle, sub_idx)

            test_acc, macro_f1, val_acc, elapsed = train_single_run(
                train_ds, val_loader, test_loader, seed=seed, device=device, steps=steps
            )
            rung_accs.append(test_acc)
            rec = {
                "technique": TECHNIQUE_NAME,
                "n": str(rung),
                "n_numeric": n_numeric,
                "seed": seed,
                "steps": steps,
                "test_accuracy": test_acc,
                "macro_f1": macro_f1,
                "val_accuracy": val_acc,
                "train_time_sec": round(elapsed, 3),
                "notes": _rung_note(n_numeric, steps=steps),
            }
            rows.append(rec)
            pd.DataFrame(rows).to_csv(ckpt_path, index=False)
            print(
                f"  [n={str(rung):>4}, seed={seed}] test_acc={test_acc:.4f}, val_acc={val_acc:.4f}, time={elapsed:.1f}s",
                flush=True,
            )
        if n_numeric == 1:
            expected_chance = 1.0 / NUM_CLASSES
            if not all(abs(a - expected_chance) < 1e-9 for a in rung_accs):
                raise AssertionError(f"n=1 sanity check failed! Expected {expected_chance}, got {rung_accs}")
            print(f"  [Sanity Check] n=1 test_acc == {expected_chance:.4f} across all seeds (balanced test set verified).", flush=True)

        print(
            f"Rung n={str(rung):>4} ({n_numeric:>5}): "
            f"test_acc = {np.mean(rung_accs):.3f} ± {np.std(rung_accs, ddof=1):.3f} "
            f"[min={np.min(rung_accs):.3f}, max={np.max(rung_accs):.3f}]",
            flush=True,
        )

    df_phase2 = pd.DataFrame(rows)
    upsert_results_csv(df_phase2, RESULTS_CSV)

    full_rows = df_phase2[df_phase2["n"] == "full"]
    full_mean = float(full_rows["test_accuracy"].mean())
    full_std = float(full_rows["test_accuracy"].std(ddof=1))
    threshold_acc = float(RELIABILITY_FRACTION * full_mean)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    threshold_payload = {
        "anchor_technique": TECHNIQUE_NAME,
        "anchor_rung": "full",
        "anchor_n": TRAIN_POOL_SIZE,
        "steps_per_run": steps,
        "checkpoint_policy": "final_step_model_no_early_stopping",
        "seeds": list(DEFAULT_SEEDS),
        "full_data_test_accuracy_mean": full_mean,
        "full_data_test_accuracy_std": full_std,
        "reliability_fraction": RELIABILITY_FRACTION,
        "reliability_threshold_accuracy": threshold_acc,
    }
    thresh_path.write_text(json.dumps(threshold_payload, indent=2), encoding="utf-8")

    rung_summary = {}
    for rung in N_LADDER:
        sub = df_phase2[df_phase2["n"] == str(rung)]
        rung_summary[str(rung)] = {
            "n_numeric": int(sub["n_numeric"].iloc[0]),
            "steps": steps,
            "test_accuracy_mean": float(sub["test_accuracy"].mean()),
            "test_accuracy_std": float(sub["test_accuracy"].std(ddof=1)),
            "test_accuracy_min": float(sub["test_accuracy"].min()),
            "test_accuracy_max": float(sub["test_accuracy"].max()),
            "per_seed_test_accuracy": {
                str(int(s)): float(a) for s, a in zip(sub["seed"], sub["test_accuracy"])
            },
            "macro_f1_mean": float(sub["macro_f1"].mean()),
            "note": str(sub["notes"].iloc[0]),
        }

    summary_payload = {
        "technique": TECHNIQUE_NAME,
        "config": {
            "architecture": "SmallCNN(base_channels=32, dropout=0.0)",
            "optimizer": "Adam",
            "lr": FIXED_LR,
            "weight_decay": FIXED_WEIGHT_DECAY,
            "steps": steps,
            "batch_size": FIXED_BATCH_SIZE,
            "sampling": "with_replacement",
            "augmentation": "none",
            "seeds": list(DEFAULT_SEEDS),
        },
        "reliability_threshold": threshold_payload,
        "rungs": rung_summary,
    }
    (RESULTS_DIR / "phase2_summary.json").write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    fig_path = FIGURES_DIR / "phase2_baseline_curve.png"
    plot_phase2_curve(df_phase2, threshold_acc=threshold_acc, out_path=fig_path)
    print(f"Locked reliability threshold: {threshold_acc:.4f} (90% of {full_mean:.4f})", flush=True)
    print(f"Saved Phase 2 figure to {fig_path}", flush=True)
    return df_phase2


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Phase 2: Plain supervised baseline learning curve.")
    parser.add_argument("--plot-only", action="store_true", help="Re-render figure from existing results CSV.")
    parser.add_argument("--benchmark-one", action="store_true", help="Run 1 seed of n=full to measure CPU runtime.")
    parser.add_argument("--steps", type=int, default=FIXED_STEPS, help="Fixed gradient steps per run.")
    parser.add_argument("--overwrite-threshold", action="store_true", help="Allow overwriting existing reliability_threshold.json.")
    parser.add_argument("--no-resume", action="store_true", help="Re-run all 50 cells instead of resuming completed ones.")
    args = parser.parse_args()
    if args.benchmark_one:
        benchmark_one_run(steps=args.steps)
    elif args.plot_only:
        df_all = pd.read_csv(RESULTS_CSV)
        df_p2 = df_all[df_all["technique"] == TECHNIQUE_NAME]
        thresh = json.loads((RESULTS_DIR / "reliability_threshold.json").read_text(encoding="utf-8"))
        plot_phase2_curve(df_p2, threshold_acc=thresh["reliability_threshold_accuracy"], out_path=FIGURES_DIR / "phase2_baseline_curve.png")
        print("Re-rendered Phase 2 baseline curve.")
    else:
        run_phase2(steps=args.steps, overwrite_threshold=args.overwrite_threshold, resume=not args.no_resume)
