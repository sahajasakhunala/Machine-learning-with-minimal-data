"""Phase 1: Deliberately induce Overfitting, Underfitting, and Good Fit on val (never test)."""

from __future__ import annotations

import argparse
import random
from dataclasses import dataclass
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.config import FIGURES_DIR, RESULTS_DIR
from src.data_pipeline import build_and_save_splits, build_base_transform, get_eval_datasets, get_subset
from src.models import HighCapacityCNN, LinearRawPixels, SmallCNN


@dataclass(frozen=True)
class RegimeSpec:
    name: str
    title: str
    n_train: int | str
    epochs: int
    batch_size: int
    lr: float
    weight_decay: float
    seed: int


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _evaluate(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = criterion(logits, y)
            total_loss += float(loss.item()) * len(y)
            correct += int((logits.argmax(dim=1) == y).sum().item())
            total += len(y)
    return total_loss / total, correct / total


def run_regime(
    spec: RegimeSpec,
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
) -> List[Dict[str, float | int | str]]:
    """Train one regime and record epoch-by-epoch train & validation loss/accuracy."""
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=spec.lr, weight_decay=spec.weight_decay)

    rows: List[Dict[str, float | int | str]] = []
    for epoch in range(1, spec.epochs + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * len(y)
            correct += int((logits.argmax(dim=1) == y).sum().item())
            total += len(y)

        train_loss = running_loss / total
        train_acc = correct / total
        val_loss, val_acc = _evaluate(model, val_loader, criterion, device)
        rows.append(
            {
                "regime": spec.name,
                "title": spec.title,
                "epoch": epoch,
                "n_train": str(spec.n_train),
                "train_loss": train_loss,
                "val_loss": val_loss,
                "train_acc": train_acc,
                "val_acc": val_acc,
            }
        )
    return rows


def plot_phase1_figure(df: pd.DataFrame, out_path) -> None:
    """Create one 3-panel figure showing Overfit, Underfit, and Good Fit loss curves with caption."""
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.2), sharey=False)
    regimes = [
        ("overfit", "1. Overfitting (HighCapacityCNN, n=20)"),
        ("underfit", "2. Underfitting (Linear Model + Heavy WD, n=full)"),
        ("good_fit", "3. Good Fit (SmallCNN, n=full)"),
    ]

    for ax, (key, title) in zip(axes, regimes):
        sub = df[df["regime"] == key]
        ax.plot(sub["epoch"], sub["train_loss"], label="Train Loss", color="#1f77b4", linewidth=2.2)
        ax.plot(sub["epoch"], sub["val_loss"], label="Validation Loss", color="#d62728", linewidth=2.2, linestyle="--")

        final = sub.iloc[-1]
        subtitle = (
            f"{title}\n"
            f"Final Train: {final['train_loss']:.3f} ({final['train_acc']:.1%})  |  "
            f"Val: {final['val_loss']:.3f} ({final['val_acc']:.1%})"
        )
        ax.set_title(subtitle, fontsize=10.5, fontweight="bold", pad=10)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Cross-Entropy Loss")
        ax.grid(True, linestyle=":", alpha=0.55)
        ax.legend(loc="best", frameon=True, fontsize=9)

    fig.suptitle(
        "Phase 1: Reference Failure & Success Regimes (5-Class CIFAR-10, Validation Slice Only)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    caption = (
        "Caption: Left (Overfitting): An unregularized HighCapacityCNN trained on n=20 memorizes the 20 training images "
        "(train loss -> 0, 100% train acc) while validation loss climbs sharply. "
        "Center (Underfitting): A raw-pixel linear classifier with heavy weight decay (wd=0.5) on all 11,000 training images "
        "lacks capacity to fit the task, leaving both train and validation loss high. "
        "Right (Good Fit): A well-sized SmallCNN trained on the full training pool converges low on both losses with a modest generalization gap."
    )
    fig.text(0.5, 0.015, caption, ha="center", va="bottom", fontsize=8.5, wrap=True)
    plt.tight_layout(rect=[0.0, 0.09, 1.0, 0.93])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def run_phase1(epochs_full: int = 12, epochs_overfit: int = 40) -> pd.DataFrame:
    """Execute the three Phase 1 reference runs and save CSV + figure."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bundle = build_and_save_splits()
    transform = build_base_transform(bundle)
    val_ds, _ = get_eval_datasets(transform=transform, bundle=bundle)
    val_loader = DataLoader(val_ds, batch_size=256, shuffle=False, num_workers=0)

    specs_and_models = [
        (
            RegimeSpec(
                name="overfit",
                title="Overfitting (n=20, HighCapacityCNN)",
                n_train=20,
                epochs=epochs_overfit,
                batch_size=20,
                lr=1e-3,
                weight_decay=0.0,
                seed=0,
            ),
            HighCapacityCNN(),
        ),
        (
            RegimeSpec(
                name="underfit",
                title="Underfitting (n=full, LinearRawPixels + wd=0.5)",
                n_train="full",
                epochs=epochs_full,
                batch_size=128,
                lr=1e-3,
                weight_decay=0.5,
                seed=0,
            ),
            LinearRawPixels(),
        ),
        (
            RegimeSpec(
                name="good_fit",
                title="Good Fit (n=full, SmallCNN)",
                n_train="full",
                epochs=epochs_full,
                batch_size=128,
                lr=1e-3,
                weight_decay=0.0,
                seed=0,
            ),
            SmallCNN(base_channels=32, dropout=0.0),
        ),
    ]

    all_rows: List[Dict[str, float | int | str]] = []
    for spec, model in specs_and_models:
        set_global_seed(spec.seed)
        train_ds = get_subset(spec.n_train, seed=spec.seed, transform=transform, bundle=bundle)
        train_loader = DataLoader(train_ds, batch_size=spec.batch_size, shuffle=True, num_workers=0)
        print(f"Running Phase 1 regime '{spec.name}' (n={len(train_ds)}, epochs={spec.epochs}) on {device}...")
        rows = run_regime(spec, model, train_loader, val_loader, device)
        last = rows[-1]
        print(
            f"  -> final epoch {last['epoch']}: "
            f"train_loss={last['train_loss']:.4f}, val_loss={last['val_loss']:.4f}, "
            f"train_acc={last['train_acc']:.3f}, val_acc={last['val_acc']:.3f}"
        )
        all_rows.extend(rows)

    df = pd.DataFrame(all_rows)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = RESULTS_DIR / "phase1_curves.csv"
    df.to_csv(csv_path, index=False)

    fig_path = FIGURES_DIR / "phase1_overfit_underfit_goodfit.png"
    plot_phase1_figure(df, fig_path)
    print(f"Saved Phase 1 curves to {csv_path}")
    print(f"Saved Phase 1 figure to {fig_path}")
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Phase 1: Overfit, Underfit, and Good Fit reference curves.")
    parser.add_argument("--plot-only", action="store_true", help="Re-render figure from existing results/phase1_curves.csv")
    args = parser.parse_args()
    if args.plot_only:
        csv_path = RESULTS_DIR / "phase1_curves.csv"
        fig_path = FIGURES_DIR / "phase1_overfit_underfit_goodfit.png"
        plot_phase1_figure(pd.read_csv(csv_path), fig_path)
        print(f"Re-rendered Phase 1 figure to {fig_path}")
    else:
        run_phase1()
