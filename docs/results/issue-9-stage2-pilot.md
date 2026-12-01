# Issue #9 compact Stage-2 pilot

The first paired live pilot completed. Across three pretrained seeds, same-possession shots increased by **0.29 percentage points per scheduled start** versus the mean of two native Sumatra controls (95% session-bootstrap CI **−1.79 to +2.29 points**). The result leaves the tactical advantage uncertain. Pretraining also showed no consistent advantage over the matched random encoders.

## Representation and counterfactual corpus

Stage 1 passed on all three seeds after 60 epochs and 18,000 optimizer updates per seed. The compact configuration used batch 256, preloaded data, BF16, a 0.001 learning rate with cosine decay, regularization 0.10, and auxiliary kinematic weight 0.25. On the same 1,200 validation episodes, every seed beat its compact random initialization on ball and lane forecasts. All three improved the earlier kinematic checkpoint's lane RMSE (0.025625 m). Two improved its ball RMSE (0.927 m). All three had worse shot log loss than the kinematic control (0.07795).

| Seed | Ball RMSE (m) | Lane RMSE (m) | Shot log loss | Minimum latent SD | Effective rank / 96 |
|---|---:|---:|---:|---:|---:|
| 11 | 0.912 | 0.025157 | 0.08545 | 0.898 | 0.281 |
| 29 | 0.913 | 0.024973 | 0.08713 | 0.906 | 0.277 |
| 47 | 0.945 | 0.025329 | 0.07973 | 0.867 | 0.281 |

The corpus retained **1,615/1,680** scheduled layouts (1,231 train, 306 validation, 78 locked offline). Each split had 100% starting-state parity. Validation was separate from the locked offline and live sets. The conservative maximum native-shot share across the four families was **32.34%** over scheduled train/validation starts and **33.89%** over retained starts. Both passed the 35% bound.

The nine Stage-2 arms used a common validation set and fixed the safety thresholds there. Validation selected stretch-wide as the fixed rule. The pretrained ranking concordance was **0.47 / 0.51 / 0.47** versus **0.52 / 0.55 / 0.45** for matched random encoders on seeds 11/29/47. All exports passed PyTorch/ONNX parity, with maximum absolute error **1.55e-6**.

| Validation policy | Top-1 same-possession shot change vs. native (pp), seeds 11 / 29 / 47 | Turnover change vs. native (pp), seeds 11 / 29 / 47 |
|---|---|---|
| Pretrained | 0.00 / +1.63 / +0.33 | −0.33 / 0.00 / 0.00 |
| Random encoder | +1.63 / +3.59 / 0.00 | 0.00 / 0.00 / 0.00 |
| Raw state | +1.31 / +0.98 / 0.00 | 0.00 / 0.00 / 0.00 |

## Held-out live evaluation

The experiment ran **400 fresh layouts across 12 deployed policies** (two native controls, one fixed policy, and three seeds each for raw-state, random-encoder and pretrained models). All inputs matched, and 387 starts per policy shared eligibility. CIs resample 20 simulator session blocks, keeping policies and repeated controls paired within each start. The xG proxy is an uncalibrated geometric measure.

| Pretrained seed mean vs. native mean | Scheduled starts, effect [95% CI] | Paired eligible starts, effect [95% CI] |
|---|---:|---:|
| Same-possession shot, percentage points | +0.29 [−1.79, +2.29] | +0.13 [−1.91, +2.19] |
| Any attacking shot, percentage points | +0.33 [−1.92, +2.42] | +0.17 [−2.04, +2.34] |
| Turnover, percentage points | +0.17 [−2.04, +2.38] | −0.09 [−2.28, +2.19] |
| xG proxy per start | +0.000042 [−0.000787, +0.000834] | +0.000000 [−0.000840, +0.000813] |

The pretrained same-possession shot effects versus native were **−0.13, +2.13, and −1.13 points** for seeds 11/29/47. Against their matched random-encoder policies they were **−2.00, 0.00, and −3.25 points**. The random encoder's seed-47 safety gate selected native-only operation. No model seed was selected using the live outcomes. These measurements are for controlled short rollouts and leave match-level performance open.

| Pretrained seed | Full execution p50 / p95 / p99 (ms) | Deadline fallbacks per eligible decision |
|---|---:|---:|
| 11 | 1.490 / 2.795 / 3.961 | 0/387 |
| 29 | 1.485 / 2.695 / 4.242 | 1/387 |
| 47 | 1.491 / 2.752 / 3.899 | 0/387 |

The measured fallback rate was under 0.5% for every policy. Tail latency in this trained-policy campaign is higher than the earlier untrained compact timing run.

The [results JSON](issue-9-stage2-pilot.json) contains all arm comparisons, corpus audits, validation choices, and artifact hashes. The unit suite passed **114 tests**. The local verification log is `outputs/issue9_compact_stage1_v1/pr_tests.log`.
