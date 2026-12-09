# Issue #21 Attack-balanced Sumatra play selection

## Issue #19 passivity audit

The audit covers 63,000 archived training ticks before the new reward fit.

| Dense reward term | Weight | Nonzero ticks | Mean absolute contribution per tick |
|---|---:|---:|---:|
| progression | 0.15 | 47,564 | 0.01201 |
| lane_gain | 0.1 | 43,141 | 0.01803 |
| shot_xg | 1 | 617 | 0.00047 |
| turnover | -0.25 | 1,532 | 0.00610 |
| opponent_shot | -0.5 | 665 | 0.00548 |
| goal | 0 | 75 | 0.00000 |
| opponent_goal | 0 | 99 | 0.00000 |

| Arena | Policy | Recycle share on eligible ticks | Shots per 20 s | Same-possession xG |
|---|---|---:|---:|---:|
| DIV_B | native | 0.0% | 0.675 | 0.0289 |
| DIV_B | native_repeat | 0.0% | 0.508 | 0.0187 |
| DIV_B | pretrained_11 | 13.1% | 0.367 | 0.0160 |
| DIV_B | pretrained_29 | 7.6% | 0.475 | 0.0198 |
| DIV_B | pretrained_47 | 7.8% | 0.483 | 0.0205 |
| DIV_A | native | 0.0% | 0.217 | 0.0101 |
| DIV_A | native_repeat | 0.0% | 0.375 | 0.0177 |
| DIV_A | pretrained_11 | 50.0% | 0.158 | 0.0067 |
| DIV_A | pretrained_29 | 3.2% | 0.392 | 0.0190 |
| DIV_A | pretrained_47 | 9.2% | 0.167 | 0.0070 |

| Arena | Policy | Recycle at fresh choices | Recycle while tied | Recycle while leading | Recycle while trailing |
|---|---|---:|---:|---:|---:|
| DIV_B | pretrained_11 | 118/947 (12.5%) | 118/947 (12.5%) | n/a | n/a |
| DIV_B | pretrained_29 | 63/859 (7.3%) | 63/859 (7.3%) | n/a | n/a |
| DIV_B | pretrained_47 | 70/931 (7.5%) | 70/931 (7.5%) | n/a | n/a |
| DIV_A | pretrained_11 | 572/1156 (49.5%) | 572/1156 (49.5%) | n/a | n/a |
| DIV_A | pretrained_29 | 36/1159 (3.1%) | 36/1159 (3.1%) | n/a | n/a |
| DIV_A | pretrained_47 | 105/1086 (9.7%) | 105/1086 (9.7%) | n/a | n/a |

Archived parallel 11v11 inference separated decision time from causal feature preparation.

| Policy | Decision p99 (ms) | Preparation p99 (ms) | Decision fallbacks |
|---|---:|---:|---:|
| pretrained_11 | 7.16 | 8.53 | 10/1166 |
| pretrained_29 | 4.91 | 8.47 | 8/1167 |
| pretrained_47 | 6.13 | 8.26 | 13/1099 |

Play frequencies are observational. The matched fits change the shot-quality weight from 1 to 4 and preserve the other reward terms and deployment margins.

## Matched reward comparison

- Seed 11 completed 25 epochs in 210.4 seconds. Its minimum validation TD loss under the new reward was 0.00771.
- Seed 29 completed 25 epochs in 202.2 seconds. Its minimum validation TD loss under the new reward was 0.00790.
- Seed 47 completed 25 epochs in 213.7 seconds. Its minimum validation TD loss under the new reward was 0.00835.


The screening cohort used 24 matched starts. The candidate failed the advancement criteria.

| Outcome | Reweighted minus Stage 19C | Session-bootstrap 95% interval |
|---|---:|---:|
| shots | -0.0417 | [-0.1944, +0.1389] |
| same_possession_xg | -0.0021 | [-0.0083, +0.0048] |
| turnovers | +0.0278 | [-0.1944, +0.2361] |
| goals | -0.0278 | [-0.0694, +0.0278] |
| opponent_goals | +0.0139 | [-0.0417, +0.0833] |

## Matched-outcome slate heads

A linear head predicts shot count, same-possession xG, turnovers, and goals from 144 matched training layouts. The head prefers predicted shot upside under independent xG and turnover constraints. Thresholds used 48 archived validation layouts.

| Frozen features | Turnover limit | Validation shots vs Stage 19C | xG delta | Turnover delta |
|---|---:|---:|---:|---:|
| ac_tactical | 0.1 | +0.069 | +0.0043 | +0.062 |
| random_encoder | 0.0 | +0.111 | +0.0057 | -0.003 |

The slate-head pilot reproduced 24 fresh physical starts.

| Comparison | Shots per segment (95% interval) | xG delta | Turnover delta | Goal-difference delta |
|---|---:|---:|---:|---:|
| Slate minus stage19c | +0.042 [-0.194, +0.264] | +0.0040 | +0.139 | -0.042 |
| Slate minus slate_random | +0.056 [-0.083, +0.194] | +0.0022 | +0.014 | -0.042 |

The slate head missed the DAgger advancement criteria.

## Bounded on-policy exploration

After both screening experiments, the exploratory policy keeps the Stage 19C scores and adds at most 0.01 to an alternative. The model must predict at least 0.1 additional shots and nonnegative changes to team xG and goals scored, with no increase in predicted turnovers. The three seed-matched policies generate new training rollouts. Their deployment value remains to be measured on fresh live starts.

## Sticky DAgger training corpus

- Train added 504 episodes and 15,120 transitions. The combined split contains 2,604 episodes. Round 4 logged 3,528 sticky starts and 21 fallbacks in 3,549 selector calls.
- Validation added 126 episodes and 3,780 transitions. The combined split contains 378 episodes. Round 4 logged 901 sticky starts and 4 fallbacks in 905 selector calls.

Action support at unheld legal decisions in the training split. The counts include any native decisions produced by inference fallback.

| Round | Arena | Choices | Non-native share | Possession recycle share | Median logged probability |
|---|---|---:|---:|---:|---:|
| 1 | DIV_A | 3,013 | 83.6% | 17.9% | 0.167 |
| 1 | DIV_B | 1,891 | 84.5% | 17.3% | 0.167 |
| 2 | DIV_A | 3,080 | 79.8% | 15.7% | 0.168 |
| 2 | DIV_B | 2,020 | 78.9% | 15.9% | 0.170 |
| 3 | DIV_A | 3,072 | 78.3% | 13.4% | 0.174 |
| 3 | DIV_B | 1,994 | 76.9% | 14.3% | 0.174 |
| 4 | DIV_A | 2,160 | 73.1% | 18.1% | 0.220 |
| 4 | DIV_B | 1,389 | 74.1% | 14.7% | 0.254 |

## Retrained action-conditioned Stage 1

Three runs completed 80 epochs each. The latent-health gate passed.

| Seed | AC tactical RMSE | Passive RMSE | Random RMSE | Ball min std, Div A / Div B | GPU wall hours |
|---|---:|---:|---:|---:|---:|
| 11 | 0.2021 | 0.2160 | 0.2353 | 0.929 / 0.894 | 0.189 |
| 29 | 0.2018 | 0.2170 | 0.2346 | 0.917 / 0.900 | 0.194 |
| 47 | 0.2021 | 0.2154 | 0.2335 | 0.914 / 0.862 | 0.183 |

## Retrained conservative TD sweep

All 36 fits completed and consumed 2.17 hours of training wall time. Margins were selected on validation layouts. The replay returns below use the archived test cohort.

| Model | Val TD | CQL | Hysteresis | Replay return vs native (95% CI) | ONNX p99 ms |
|---|---:|---:|---:|---:|---:|
| ac_tactical_11 | 0.00899 | 0.03 | 0 | +0.102 [-0.163, +0.476] | 1.218 |
| passive_pretrained_11 | 0.00875 | 0.01 | 0 | +0.062 [-0.179, +0.319] | 1.230 |
| random_encoder_11 | 0.00940 | 0.03 | 0.015 | +0.089 [+0.008, +0.229] | 1.243 |
| raw_state_11 | 0.00910 | 0.03 | 0.005 | +0.097 [+0.005, +0.247] | 0.708 |
| ac_tactical_29 | 0.00908 | 0.03 | 0 | -0.100 [-0.357, +0.061] | 1.700 |
| passive_pretrained_29 | 0.00898 | 0.03 | 0 | +0.145 [-0.190, +0.570] | 1.999 |
| random_encoder_29 | 0.00851 | 0.01 | 0.005 | -0.005 [-0.031, +0.013] | 1.277 |
| raw_state_29 | 0.00827 | 0.01 | 0.015 | -0.012 [-0.030, +0.009] | 0.226 |
| ac_tactical_47 | 0.00949 | 0.03 | 0 | +0.037 [-0.169, +0.278] | 1.224 |
| passive_pretrained_47 | 0.00902 | 0.03 | 0.005 | +0.091 [-0.110, +0.290] | 1.809 |
| random_encoder_47 | 0.00932 | 0.03 | 0.015 | -0.065 [-0.188, +0.016] | 1.035 |
| raw_state_47 | 0.00916 | 0.03 | 0.015 | +0.004 [+0.000, +0.012] | 0.287 |

## Exploratory Q-only export

The probe alternated 500 calls per graph while the simulator pilot was running. Both variants used the same checkpoint and requested only Q scores. The portable export retains both outputs.

| Seed | Original p99 (ms) | Q-only p99 (ms) | Maximum Q error vs PyTorch |
|---|---:|---:|---:|
| 11 | 13.64 | 12.00 | 2.31e-07 |
| 29 | 12.01 | 13.26 | 1.49e-07 |
| 47 | 13.91 | 13.88 | 3.13e-07 |

The initial qualification stopped before launching the first arm after 4 background CPU preflight windows exceeded the idle threshold. The quiet-window retry uses the same limits.

The retry recorded 48 further windows above the idle threshold.

The final live win gate remains open.

## Reproduction

1. Run `python -m ssl_levjepa.attack_dagger audit` on the Issue #17 packed Round 3 corpus and Issue #19 live evidence and `--traces` pointing to its live captures. Run `fit-reward` with the Issue #19 action-conditioned encoder and sweep.
2. Run `attack_dagger pilot` with those fits and the same simulator overlay. A passing pilot permits `attack_dagger dagger` to collect Round 4.
   The matched-outcome follow-up uses `attack_slate study`, `attack_slate pilot`, and `attack_slate dagger` with the archived full slates, original Stage 19C checkpoints, and fresh live starts.
   The fallback training-data experiment uses `attack_slate bounded-dagger` after reporting both pilots.
3. Use `train_play pack` with all four captures, then run `ac_tactical_stage1 --epochs 80` and `tactical_play_sweep --attack-balanced` on the new corpus.
4. Run `tactical_live_eval --fresh --stage qualification` when the host is quiet. Run `tactical_live_eval --fresh --stage live` for the independent paired comparison. Both phases use the same sweep.
