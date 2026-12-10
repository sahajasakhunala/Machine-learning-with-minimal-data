"""Phase 8: Few-Shot Learning (Prototypical Nearest-Centroid & Cosine k-NN on frozen ResNet-18 features)."""

from __future__ import annotations

import json
import time
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score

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
from src.phase5_transfer import extract_resnet18_features

TECH_PROTONET = "phase8_protonet_frozen"
TECH_KNN = "phase8_knn_cosine"
FEATURE_CACHE_PATH = RESULTS_DIR / "phase8_resnet18_features.pt"


def _load_or_extract_features(device: torch.device) -> Tuple[dict, dict, dict]:
    """Extract and cache frozen ResNet-18 224x224 embeddings once so all arms share identical features."""
    if FEATURE_CACHE_PATH.exists():
        cached = torch.load(FEATURE_CACHE_PATH, map_location="cpu", weights_only=False)
        return cached["train_pool"], cached["val"], cached["test"]

    bundle = build_and_save_splits()
    print("Extracting & caching frozen ResNet-18 (224x224) features for Phase 8...")
    feat_train_pool = extract_resnet18_features(bundle.images, bundle.train_pool_idx, device)
    y_train_pool = torch.from_numpy(bundle.labels[bundle.train_pool_idx]).long()
    feat_val = extract_resnet18_features(bundle.images, bundle.val_idx, device)
    y_val = torch.from_numpy(bundle.labels[bundle.val_idx]).long()
    feat_test = extract_resnet18_features(bundle.images, bundle.test_idx, device)
    y_test = torch.from_numpy(bundle.labels[bundle.test_idx]).long()

    payload = {
        "train_pool": {"x": feat_train_pool, "y": y_train_pool},
        "val": {"x": feat_val, "y": y_val},
        "test": {"x": feat_test, "y": y_test},
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(payload, FEATURE_CACHE_PATH)
    return payload["train_pool"], payload["val"], payload["test"]


def _eval_protonet(
    x_sup: torch.Tensor,
    y_sup: torch.Tensor,
    x_query: torch.Tensor,
    y_query: torch.Tensor,
) -> Tuple[float, float]:
    """Nearest-centroid (cosine) over classes present in the support set."""
    x_sup_n = F.normalize(x_sup, dim=1)
    x_q_n = F.normalize(x_query, dim=1)

    present_classes = torch.unique(y_sup, sorted=True)
    protos = []
    for c in present_classes:
        proto = x_sup_n[y_sup == c].mean(dim=0)
        protos.append(F.normalize(proto, dim=0))
    proto_mat = torch.stack(protos, dim=0)  # (C_present, D)

    sims = x_q_n @ proto_mat.T  # (N_q, C_present)
    pred_idx = sims.argmax(dim=1)
    y_pred = present_classes[pred_idx].numpy()
    y_true = y_query.numpy()
    acc = float((y_pred == y_true).mean())
    macro_f1 = float(f1_score(y_true, y_pred, labels=list(range(NUM_CLASSES)), average="macro", zero_division=0))
    return acc, macro_f1


def _eval_knn_cosine(
    x_sup: torch.Tensor,
    y_sup: torch.Tensor,
    x_query: torch.Tensor,
    y_query: torch.Tensor,
    k_max: int = 5,
) -> Tuple[float, float]:
    """Cosine-weighted k-NN with k = min(k_max, len(support))."""
    k = min(k_max, len(x_sup))
    x_sup_n = F.normalize(x_sup, dim=1)
    x_q_n = F.normalize(x_query, dim=1)

    sims = x_q_n @ x_sup_n.T  # (N_q, N_sup)
    topk_sims, topk_idx = torch.topk(sims, k=k, dim=1)
    topk_labels = y_sup[topk_idx]  # (N_q, k)

    # Cosine-weighted voting (clamp negative similarities to 0 for stability)
    weights = torch.clamp(topk_sims, min=0.0) + 1e-6
    scores = torch.zeros((len(x_query), NUM_CLASSES), dtype=torch.float32)
    scores.scatter_add_(1, topk_labels, weights)
    y_pred = scores.argmax(dim=1).numpy()
    y_true = y_query.numpy()
    acc = float((y_pred == y_true).mean())
    macro_f1 = float(f1_score(y_true, y_pred, labels=list(range(NUM_CLASSES)), average="macro", zero_division=0))
    return acc, macro_f1


def _summarize(rows: List[dict]) -> dict:
    df = pd.DataFrame(rows)
    out = {}
    for tech, grp in df.groupby("technique"):
        tech_dict = {}
        for nk, ngrp in grp.groupby("n"):
            tech_dict[str(nk)] = {
                "n_numeric": int(ngrp["n_numeric"].iloc[0]),
                "test_accuracy_mean": float(ngrp["test_accuracy"].mean()),
                "test_accuracy_std": float(ngrp["test_accuracy"].std(ddof=1)),
                "test_accuracy_min": float(ngrp["test_accuracy"].min()),
                "test_accuracy_max": float(ngrp["test_accuracy"].max()),
                "per_seed_test_accuracy": {
                    str(int(r["seed"])): float(r["test_accuracy"]) for _, r in ngrp.sort_values("seed").iterrows()
                },
            }
        out[tech] = tech_dict
    return out


def plot_phase8_curves() -> None:
    df = pd.read_csv(RESULTS_CSV)
    fig, ax = plt.subplots(figsize=(9, 5.5))
    styles = [
        ("phase2_baseline", "Phase 2: Scratch Baseline (32x32)", "--", "o", "#7f7f7f"),
        ("phase5_linear_probe", "Phase 5a: Frozen ResNet-18 Linear Probe (2500 steps)", "-.", "s", "#2ca02c"),
        (TECH_PROTONET, "Phase 8a: Frozen ResNet-18 ProtoNet (0 steps)", "-", "^", "#1f77b4"),
        (TECH_KNN, "Phase 8b: Frozen ResNet-18 Cosine k-NN (0 steps)", "-", "D", "#d62728"),
    ]
    for tech, label, ls, marker, color in styles:
        sub = df[df["technique"] == tech]
        if sub.empty:
            continue
        xs, means, stds = [], [], []
        for nk in N_LADDER:
            s = sub[sub["n"].astype(str) == str(nk)]
            if s.empty:
                continue
            xs.append(TRAIN_POOL_SIZE if nk == "full" else int(nk))
            means.append(s["test_accuracy"].mean() * 100.0)
            stds.append(s["test_accuracy"].std(ddof=1) * 100.0)
        xs_arr, m_arr, s_arr = np.array(xs), np.array(means), np.array(stds)
        ax.plot(xs_arr, m_arr, linestyle=ls, marker=marker, color=color, linewidth=2, label=label)
        ax.fill_between(xs_arr, m_arr - s_arr, m_arr + s_arr, color=color, alpha=0.14)

    thresh_path = RESULTS_DIR / "reliability_threshold.json"
    if thresh_path.exists():
        thresh = json.loads(thresh_path.read_text(encoding="utf-8"))["reliability_threshold_accuracy"] * 100.0
        ax.axhline(thresh, color="black", linestyle=":", linewidth=1.5, label=f"Reliability Threshold ({thresh:.2f}%)")

    ax.set_xscale("log")
    ax.set_xlabel("Labeled Training Samples (n, log scale)")
    ax.set_ylabel("Test Accuracy (%)")
    ax.set_title("Phase 8: Non-Parametric Few-Shot vs. Parametric Linear Probe (Frozen ResNet-18)")
    ax.grid(True, which="both", linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", fontsize=8.5)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    out_fig = FIGURES_DIR / "phase8_few_shot_curve.png"
    fig.tight_layout()
    fig.savefig(out_fig, dpi=180)
    plt.close(fig)
    print(f"Saved {out_fig}")


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Phase 8 on device={device}")
    bundle = build_and_save_splits()
    train_pool, val_data, test_data = _load_or_extract_features(device)
    global_to_local = {int(g): i for i, g in enumerate(bundle.train_pool_idx.tolist())}

    all_rows: List[dict] = []
    for tech in (TECH_PROTONET, TECH_KNN):
        print(f"=== Running {tech} ===")
        for nk in N_LADDER:
            n_num = TRAIN_POOL_SIZE if nk == "full" else int(nk)
            for seed in DEFAULT_SEEDS:
                t0 = time.time()
                pos = get_subset_indices(bundle, nk, seed)
                local_pos = [global_to_local[int(g)] for g in pos]
                x_sup = train_pool["x"][local_pos]
                y_sup = train_pool["y"][local_pos]

                if tech == TECH_PROTONET:
                    val_acc, _ = _eval_protonet(x_sup, y_sup, val_data["x"], val_data["y"])
                    test_acc, test_f1 = _eval_protonet(x_sup, y_sup, test_data["x"], test_data["y"])
                    note = "ckpt=non_parametric,res=224,frozen_resnet18_cached,n_lt_C_ceiling" if n_num < NUM_CLASSES else "ckpt=non_parametric,res=224,frozen_resnet18_cached"
                else:
                    val_acc, _ = _eval_knn_cosine(x_sup, y_sup, val_data["x"], val_data["y"], k_max=5)
                    test_acc, test_f1 = _eval_knn_cosine(x_sup, y_sup, test_data["x"], test_data["y"], k_max=5)
                    k_eff = min(5, n_num)
                    note = f"ckpt=non_parametric,res=224,frozen_resnet18_cached,k={k_eff}" + (",n_lt_C_ceiling" if n_num < NUM_CLASSES else "")

                all_rows.append(
                    {
                        "phase": "phase8",
                        "technique": tech,
                        "n": str(nk),
                        "n_numeric": n_num,
                        "seed": seed,
                        "test_accuracy": test_acc,
                        "macro_f1": test_f1,
                        "val_accuracy": val_acc,
                        "train_time_sec": round(time.time() - t0, 4),
                        "steps": 0,
                        "notes": note,
                    }
                )
            accs = [r["test_accuracy"] for r in all_rows if r["technique"] == tech and r["n"] == str(nk)]
            print(f"  {tech} n={str(nk):>4}: test_acc = {np.mean(accs):.3f} ± {np.std(accs, ddof=1):.3f}")

    df_out = pd.DataFrame(all_rows)
    upsert_results_csv(df_out, RESULTS_CSV)
    df_out.to_csv(RESULTS_DIR / "phase8_checkpoint.csv", index=False)

    summary = {
        "protocol_exception_note": (
            "Phase 8 methods are non-parametric (steps=0, ckpt=non_parametric) and are compared to "
            "parametric phase5_linear_probe (steps=2500) on identical cached frozen 224x224 ResNet-18 features, not on step budget."
        ),
        "n_lt_C_note": "At n=1 and n=2 (n < C=5), ProtoNet can only predict classes present in the support set and k-NN reduces to 1-NN/2-NN (ceiling-limited).",
        "variants": _summarize(all_rows),
    }
    (RESULTS_DIR / "phase8_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    plot_phase8_curves()
    print("Phase 8 complete.")


if __name__ == "__main__":
    main()
