# Phase 9: Final Showdown Report

- **Locked Reliability Threshold**: `64.93%` (`0.90 × Phase 2 baseline full-data mean 72.14%`).
- **Cross-Phase Holm Policy**: Minimum-`n` crossings are **descriptive** across phases (not cross-phase Holm-corrected). Paired differences and verdicts beside each crossing come from each phase's own within-phase Holm-corrected `df=4` analysis.
- **`n < C` Note**: Rungs `n=1` and `n=2` are below `C=5` classes and are ceiling-limited.

| Technique | Protocol | Min `n` (Mean >= 64.93%) | Mean ± Std | Matched Reference | Paired Diff & 95% CI (`df=4`) | Within-Phase Holm Verdict |
|---|---|---:|---:|---|---|---|
| Phase 2: Scratch Baseline | 32x32 SmallCNN, 2500 steps | full | 72.14% ± 3.71% | — (Anchor) | — | Anchor (0.90 x full) |
| Phase 4a: Light Aug (Crop+Flip) | 32x32 SmallCNN, 2500 steps | full | 70.82% ± 4.59% | phase2_baseline | — | — |
| Phase 4b: Strong Aug (+Jitter+Cutout) | 32x32 SmallCNN, 2500 steps | full | 69.13% ± 2.41% | phase2_baseline | -3.01 pts [-9.06, +3.03] | no detectable difference (inconclusive at 5 seeds) |
| Phase 5a: ResNet-18 Linear Probe | 224x224 frozen ResNet-18, 2500 steps | 20 | 70.95% ± 3.05% | phase2_baseline (recipe) | +32.11 pts [+24.40, +39.82] | phase5_linear_probe > phase2_baseline |
| Phase 5b: ResNet-18 Fine-Tune | 128x128 ResNet-18, 2500 steps | 20 | 65.59% ± 1.34% | phase2_baseline (recipe) | +26.75 pts [+20.43, +33.08] | phase5_finetune > phase2_baseline |
| Phase 6a: RotNet Frozen Probe | 32x32, 2840 pretext + 2500 steps (1 enc seed) | Not reached | — | phase2_baseline | — | — |
| Phase 6b: RotNet Fine-Tune | 32x32, 2840 pretext + 2500 steps (1 enc seed) | full | 75.10% ± 0.33% | phase2_baseline | +2.96 pts [-1.61, +7.53] | inconclusive after Holm (p_holm=1.0000, m=30) |
| Phase 8a: Frozen ProtoNet | 224x224 frozen ResNet-18, 0 steps | 20 | 71.81% ± 2.37% | phase5_linear_probe | +0.86 pts [-2.34, +4.07] | inconclusive after Holm (p_holm=1.0000, m=20) |
| Phase 8b: Frozen Cosine k-NN | 224x224 frozen ResNet-18, 0 steps | 20 | 68.38% ± 3.65% | phase5_linear_probe | -2.57 pts [-4.20, -0.94] | inconclusive after Holm (p_holm=0.1533, m=20) |
