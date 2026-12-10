# Teaching Machines With Very Little Data

A controlled, statistically rigorous empirical study of how image classification accuracy degrades as labeled training data shrinks—and how regularization, data augmentation, transfer learning, self-supervised pretraining, semi-supervised learning, and non-parametric few-shot methods recover performance across a strictly nested, class-stratified sample-size ladder.

---

## Experimental Design

### Dataset and Splits
- **Source**: 5-class subset of CIFAR-10 (`airplane`, `automobile`, `bird`, `cat`, `dog`; 30,000 `32x32` RGB images).
- **Disjoint Splits** (`data/splits/cifar10_5class_splits.json`):
  - `train_pool`: `11,000` labeled images (2,200 per class)
  - `unlabeled`: `10,000` images (`hide_labels=True` during training; ground-truth labels used only post-hoc for diagnostics)
  - `val`: `3,000` images
  - `test`: `6,000` images
- **Normalization**: Channel-wise mean and standard deviation computed exclusively on `train_pool` and shared across all splits.

### Strictly Nested, Stratified `n`-Ladder
Every technique is evaluated across 10 sample-size rungs and 5 random seeds (`0..4`):

`n in [1, 2, 5, 10, 20, 50, 100, 200, 500, full (11,000)]`

- **Nesting**: For each seed, smaller rungs are strict subsets of larger rungs.
- **`n < C` Regime (`n=1`, `n=2`)**: Because `C = 5` classes, `n=1` and `n=2` cannot represent all classes and are ceiling-limited (`0.200` accuracy at `n=1`). These rungs serve as pipeline sanity checks rather than 5-class performance comparisons.

### Locked Reliability Threshold
- **Anchor**: `phase2_baseline` (`SmallCNN`, `32x32`, no augmentation, `2,500` gradient steps, `ckpt=final_step`) at `n=full` (`11,000` samples) achieves `72.14% ± 3.71%` test accuracy.
- **Threshold (`results/reliability_threshold.json`)**: `0.90 x 0.721433 = 64.93%` (`0.64929`), write-once locked.

### Statistical Protocol
- **Paired Intervals**: All comparisons use paired `df=4` two-sided 95% t-intervals across the 5 matched seeds.
- **Multiple-Comparison Control**:
  - Within-phase Holm-Bonferroni correction is applied across the pre-registered family of contrasts x rungs (`m=30` for Phases 6 and 7; `m=20` for Phase 8).
  - Cross-phase minimum-`n` threshold crossings in Phase 9 are reported descriptively, paired with each arm's within-phase Holm-corrected interval against its matched reference.
  - Inconclusive intervals (crossing 0 or `p_holm >= 0.05`) are reported as inconclusive, never as equality.

---

## Phases and Key Findings

| Phase | Module | Method Summary | Key Protocol & Findings |
|---|---|---|---|
| **0–1** | `src/phase0_build_data.py`, `src/phase1_overfit_underfit.py` | Split generation & overfit/underfit/good-fit diagnostics | Verified disjointness, `train_pool`-only normalization, and capacity regimes. |
| **2** | `src/phase2_baseline.py` | Scratch `SmallCNN` (`32x32`, no aug) | `2,500` steps, `ckpt=final_step`. Crosses `64.93%` only at `n=full` (`72.14% ± 3.71%`). |
| **3–4** | `src/phase3_regularization.py`, `src/phase4_augmentation.py` | Weight decay + dropout; light (`Crop+Flip`) and strong (`+Jitter+Cutout`) augmentation | `2,500` steps. Light and strong augmentation cross `64.93%` at `n=full` (`70.82%` and `69.13%`). |
| **5** | `src/phase5_transfer.py` | ImageNet-pretrained `ResNet-18` frozen linear probe (`224x224`) and end-to-end fine-tune (`128x128`) | Recipe-level comparison. Both cross `64.93%` in the mean at `n=20` (`70.95% ± 3.05%` probe; `65.59% ± 1.34%` fine-tune). Fine-tune reaches `94.5%` at `n=full`. |
| **6** | `src/phase6_self_supervised.py` | RotNet 4-way rotation pretext (`2,840` steps on `9,000` unlabeled, `1,000` held-out pretext val = `67.6%`) + `2,500` downstream steps | Shared `seed=42` encoder caveat; Holm `m=30`. `phase6_ssl_probe` beats scratch at `n=50` (`+4.16` pts, `p_holm=0.0376`). `phase6_ssl_finetune` beats scratch at `n=50` (`+2.39` pts, `p_holm=0.0013`) and `n=200` (`+2.20` pts, `p_holm=0.0034`), crossing `64.93%` at `n=full` (`75.10%`). |
| **7** | `src/phase7_semi_supervised.py` | 3-round pseudo-labeling (`834+833+833` steps, `conf >= 0.90`, top-64 fallback) & FixMatch (`conf >= 0.90`, weak/strong consistency) | Holm `m=30`. Neither arm beat its paired baseline after Holm. Diagnostic revealed confirmation bias in pseudo-labeling at `n=50..200` (coverage expanded to ~65% while pseudo-label accuracy dropped 6–8 pts) and a noisy `-14.32` pt collapse at `n=500`. |
| **8** | `src/phase8_few_shot.py` | Non-parametric `phase8_protonet_frozen` & `phase8_knn_cosine` (`steps=0`, `ckpt=non_parametric`) on cached `224x224` frozen `ResNet-18` features | Holm `m=20` vs. `phase5_linear_probe` (`2,500` SGD steps). Both cross `64.93%` at `n=20` (`71.81%` ProtoNet; `68.38%` k-NN) and are competitive at small `n`; the trained linear head gains `1.57–5.50` pts at `n=full` (`p_holm <= 0.0002`). |
| **9** | `src/phase9_showdown.py` | Cross-phase showdown table, master learning curve, and final report | Outputs `results/phase9_report.md`, `results/phase9_showdown.json`, and `figures/phase9_master_showdown.png`. |

---

## Repository Structure

```text
.
├── src/
│   ├── config.py                    # Paths, N_LADDER, DEFAULT_SEEDS, class definitions
│   ├── data_pipeline.py             # Disjoint split builder, stratified nested subsetter, normalization
│   ├── models.py                    # SmallCNN and ResNet-18 wrappers
│   ├── phase0_build_data.py         # Phase 0 split generation
│   ├── phase1_overfit_underfit.py   # Phase 1 capacity & regime diagnostics
│   ├── phase2_baseline.py           # Phase 2 scratch baseline & threshold locking
│   ├── phase3_regularization.py     # Phase 3 weight decay & dropout
│   ├── phase4_augmentation.py       # Phase 4 light & strong augmentation
│   ├── phase5_transfer.py           # Phase 5 frozen probe & fine-tuning
│   ├── phase6_self_supervised.py    # Phase 6 RotNet pretext + probe/fine-tune
│   ├── phase7_semi_supervised.py    # Phase 7 3-round pseudo-labeling & FixMatch
│   ├── phase8_few_shot.py           # Phase 8 ProtoNet & cosine k-NN (cached features)
│   ├── phase9_showdown.py           # Phase 9 showdown table, master plot, & report
│   └── analyze_batch{3..7}.py       # Protocol checks & Holm-corrected df=4 paired analyses
├── tests/                           # Pytest verification suite (phases 0–9)
├── results/                         # Locked threshold, checkpoints, summaries, paired analyses
└── figures/                         # Learning curves and diagnostic plots
```

---

## Verification

Run the test suite to verify split disjointness, hidden-label isolation, protocol matching (`steps`, `ckpt`), and generated outputs:

```bash
python -m pytest -v
```

Regenerate the Phase 9 showdown table and master figure from `results/experiment_results.csv`:

```bash
python -m src.phase9_showdown
```
