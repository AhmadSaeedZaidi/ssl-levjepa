# Issue #19: Action-Conditioned Tactical Entity-JEPA & Structured Play Selector

- **Stage 19B Latent Health Gate (`min_dim_std >= 0.75`):** PASSED
- **Stage 19C ONNX Export Gate (`parity < 1e-5`, standalone `p99 < 2.5 ms`):** PASSED
- **Stage 19D Isolated 11v11 Qualification (`p99 < 2.5 ms`, `fallbacks < 0.5%`):** FAILED (see concurrent host CPU load note below)
- **Stage 19D Paired Live Evaluation:** 2880 segments (240 per arm across Div B 6v6 and Div A 11v11); exact initial kinematics matched on 240/240 layout starts.

## Stage 19A: Controlled Stage-2 Ablation

Tested role-structured entity pooling (`ball`, `ally_mean`, `opp_mean`, `ally_max`), decoupled `future_fuse` head, `latent_weight=0.0`, `reg_weight=0.0`, `dropout=0.15`, `weight_decay=0.05`, and `alpha_cql=0.1` across 3 seeds × 3 arms on `packed_round3`.

- Constant-mean validation TD baseline: scoreboard = `0.04283`, dense tactical = `0.00683`.
- ONNX check (`pretrained_11` structured): parity = `True`, max error = `1.01e-06`, standalone p99 = `1.467 ms`.

| Config | Arm | Best Ep | Val TD | Terminal Huber | Follow-up Agree | Coverage Test Agree | Coverage vs Native (95% CI) |
|---|---|---:|---:|---:|---:|---:|---:|
| structured_scoreboard | pretrained_11 | 1 | 0.04164 | 0.01500 | 44.9% | 51.9% | -0.085 [-0.382, +0.224] |
| structured_scoreboard | random_encoder_11 | 4 | 0.04353 | 0.02122 | 47.2% | 52.4% | +0.078 [+0.000, +0.225] |
| structured_scoreboard | raw_state_11 | 5 | 0.04316 | 0.01640 | 46.1% | 49.3% | +0.007 [-0.381, +0.443] |
| structured_scoreboard | pretrained_29 | 1 | 0.04337 | 0.01431 | 44.9% | 51.2% | -0.146 [-0.421, +0.062] |
| structured_scoreboard | random_encoder_29 | 4 | 0.04181 | 0.01078 | 46.1% | 51.9% | +0.093 [+0.003, +0.258] |
| structured_scoreboard | raw_state_29 | 6 | 0.04074 | 0.01048 | 41.6% | 51.6% | +0.033 [-0.370, +0.491] |
| structured_scoreboard | pretrained_47 | 1 | 0.04201 | 0.02174 | 48.3% | 54.3% | +0.143 [-0.193, +0.559] |
| structured_scoreboard | random_encoder_47 | 2 | 0.04456 | 0.01855 | 42.7% | 50.7% | +0.107 [+0.005, +0.250] |
| structured_scoreboard | raw_state_47 | 6 | 0.04250 | 0.01645 | 48.3% | 49.7% | +0.051 [-0.094, +0.218] |
| structured_dense | pretrained_11 | 5 | 0.00672 | 0.00629 | 47.2% | 50.0% | +0.145 [-0.084, +0.401] |
| structured_dense | random_encoder_11 | 16 | 0.00727 | 0.00755 | 46.1% | 52.3% | +0.172 [+0.020, +0.330] |
| structured_dense | raw_state_11 | 34 | 0.00695 | 0.00793 | 47.2% | 53.6% | +0.096 [+0.008, +0.242] |
| structured_dense | pretrained_29 | 5 | 0.00684 | 0.00656 | 53.9% | 51.0% | +0.101 [-0.183, +0.457] |
| structured_dense | random_encoder_29 | 5 | 0.00633 | 0.00359 | 47.2% | 50.7% | -0.004 [-0.033, +0.018] |
| structured_dense | raw_state_29 | 6 | 0.00624 | 0.00352 | 52.8% | 49.3% | +0.021 [-0.010, +0.054] |
| structured_dense | pretrained_47 | 5 | 0.00716 | 0.00906 | 53.9% | 54.9% | +0.117 [-0.008, +0.290] |
| structured_dense | random_encoder_47 | 18 | 0.00721 | 0.00789 | 47.2% | 51.0% | -0.015 [-0.106, +0.058] |
| structured_dense | raw_state_47 | 26 | 0.00699 | 0.00813 | 49.4% | 52.6% | +0.083 [+0.007, +0.215] |

## Stage 19B v2: Action-Conditioned Tactical Stage-1 Entity-JEPA

Trained for 80 epochs (`bf16`, `batch_size=256`, `lr=1e-3`, cosine decay, `reg_weight=0.10` including explicit ball-token VICReg, `aux_kinematic_weight=0.25`, `aux_tactical_weight=0.50`) on 56,700 multi-arena transitions.

Held-out `packed_round3` 5-channel dense tactical consequence RMSE (`raw_state` baseline = `0.23052`):

| Seed | Arm | DIV_A Ball Min Std | DIV_B Ball Min Std | DIV_A 1s Ball/Lane (m) | DIV_B 1s Ball/Lane (m) | Dense Tactical RMSE |
|---|---|---:|---:|---|---|---:|
| 11 | random_encoder | 0.290 | 0.335 | 1.392 / 0.0906 | 1.333 / 0.0593 | 0.23259 |
| 11 | passive_pretrained | 0.764 | 0.862 | 0.947 / 0.0854 | 0.928 / 0.0501 | 0.21401 |
| 11 | ac_tactical_pretrained | 0.878 | 0.789 | 0.974 / 0.0869 | 0.921 / 0.0531 | 0.20035 |
| 29 | random_encoder | 0.261 | 0.289 | 1.419 / 0.0896 | 1.346 / 0.0591 | 0.23240 |
| 29 | passive_pretrained | 0.817 | 0.881 | 0.934 / 0.0847 | 0.924 / 0.0512 | 0.21512 |
| 29 | ac_tactical_pretrained | 0.866 | 0.850 | 0.964 / 0.0851 | 0.922 / 0.0519 | 0.20144 |
| 47 | random_encoder | 0.276 | 0.308 | 1.379 / 0.0891 | 1.313 / 0.0577 | 0.23075 |
| 47 | passive_pretrained | 0.796 | 0.867 | 0.933 / 0.0847 | 0.925 / 0.0495 | 0.21333 |
| 47 | ac_tactical_pretrained | 0.876 | 0.851 | 0.973 / 0.0864 | 0.934 / 0.0521 | 0.19981 |

## Stage 19C: Dense-Scale Conservative TD-JEPA Sweep & ONNX Qualification

Swept `alpha_cql in [0.0, 0.01, 0.03]` and `margin in [0.0, 0.005, 0.015, 0.03, 0.06]` with `dense_tactical=True` (`const_val_td=0.00683`).

| Arm | Alpha | Margin | Best Ep | Val TD | Term Huber | Cov Test Agree | Greedy vs Native (95% CI) | Gated vs Native (95% CI) | ONNX Err | Standalone p99 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ac_tactical_11 | 0.01 | 0.005 | 5 | 0.00677 | 0.00641 | 56.1% | +0.289 [+0.092, +0.580] | +0.155 [-0.095, +0.500] | 8.94e-07 | 1.404 |
| passive_pretrained_11 | 0.01 | 0.000 | 5 | 0.00671 | 0.00631 | 51.0% | +0.120 [-0.116, +0.377] | +0.120 [-0.116, +0.377] | 9.09e-07 | 1.755 |
| random_encoder_11 | 0.03 | 0.030 | 21 | 0.00723 | 0.00832 | 52.7% | +0.006 [-0.352, +0.329] | +0.009 [+0.000, +0.027] | 2.09e-07 | 1.841 |
| raw_state_11 | 0.03 | 0.000 | 24 | 0.00705 | 0.00833 | 54.2% | +0.026 [+0.006, +0.047] | +0.026 [+0.006, +0.047] | 3.58e-07 | 0.347 |
| ac_tactical_29 | 0.03 | 0.000 | 3 | 0.00703 | 0.00563 | 54.9% | +0.259 [-0.001, +0.551] | +0.259 [-0.001, +0.551] | 7.53e-07 | 1.944 |
| passive_pretrained_29 | 0.01 | 0.000 | 5 | 0.00682 | 0.00662 | 49.1% | -0.098 [-0.243, +0.034] | -0.098 [-0.243, +0.034] | 1.01e-06 | 1.525 |
| random_encoder_29 | 0.01 | 0.000 | 5 | 0.00630 | 0.00356 | 50.9% | +0.002 [+0.000, +0.005] | +0.002 [+0.000, +0.005] | 2.09e-07 | 1.654 |
| raw_state_29 | 0.03 | 0.000 | 6 | 0.00625 | 0.00357 | 49.6% | +0.025 [-0.004, +0.054] | +0.025 [-0.004, +0.054] | 3.58e-07 | 0.321 |
| ac_tactical_47 | 0.01 | 0.005 | 5 | 0.00752 | 0.01016 | 53.6% | +0.177 [-0.040, +0.426] | +0.145 [+0.018, +0.319] | 7.75e-07 | 1.374 |
| passive_pretrained_47 | 0.01 | 0.005 | 7 | 0.00716 | 0.01019 | 51.9% | -0.083 [-0.216, +0.047] | -0.003 [-0.176, +0.165] | 8.34e-07 | 1.327 |
| random_encoder_47 | 0.03 | 0.005 | 18 | 0.00724 | 0.00840 | 51.9% | -0.070 [-0.217, +0.055] | -0.087 [-0.230, +0.037] | 1.79e-07 | 1.336 |
| raw_state_47 | 0.03 | 0.015 | 20 | 0.00706 | 0.00786 | 53.3% | +0.094 [+0.002, +0.241] | +0.015 [+0.000, +0.037] | 4.25e-07 | 0.323 |

Paired `coverage_slates` test contrasts (`ac_tactical` minus each matched control):

| Seed | Mode | vs `passive_pretrained` | vs `random_encoder` | vs `raw_state` |
|---|---|---|---|---|
| 11 | greedy | +0.169 [-0.034, +0.359] | +0.283 [-0.023, +0.597] | +0.264 [+0.059, +0.556] |
| 11 | gated | +0.035 [-0.174, +0.247] | +0.146 [-0.095, +0.473] | +0.129 [-0.118, +0.472] |
| 29 | greedy | +0.358 [+0.048, +0.693] | +0.258 [-0.002, +0.550] | +0.234 [-0.042, +0.545] |
| 29 | gated | +0.358 [+0.048, +0.693] | +0.258 [-0.002, +0.550] | +0.234 [-0.042, +0.545] |
| 47 | greedy | +0.260 [+0.046, +0.490] | +0.246 [+0.047, +0.488] | +0.083 [-0.063, +0.238] |
| 47 | gated | +0.148 [-0.036, +0.363] | +0.232 [+0.017, +0.484] | +0.130 [-0.006, +0.303] |

## Stage 19D: Isolated 11v11 Qualification & 240-Segment/Arm Live Evaluation

Isolated 11v11 qualification (24 × 20s segments per arm; standalone ONNX p99 was `0.321–1.944 ms`, while host concurrent desktop multitasking ran during Java qualification):

| Live Arm | Stage-19C Model | Margin | Eligible Calls | Fallbacks | Java Latency p50 / p95 / p99 (ms) | Gate Pass |
|---|---|---:|---:|---:|---|---|
| pretrained_11 | ac_tactical_11 | 0.005 | 252 | 0 (0.00%) | 1.428 / 2.291 / 3.264 | False |
| pretrained_29 | ac_tactical_29 | 0.000 | 231 | 0 (0.00%) | 1.278 / 1.926 / 2.710 | False |
| pretrained_47 | ac_tactical_47 | 0.005 | 200 | 0 (0.00%) | 1.334 / 1.938 / 2.250 | True |
| random_encoder_11 | random_encoder_11 | 0.030 | 230 | 1 (0.43%) | 1.278 / 1.905 / 2.705 | False |
| random_encoder_29 | random_encoder_29 | 0.000 | 225 | 0 (0.00%) | 1.338 / 1.919 / 2.305 | True |
| random_encoder_47 | random_encoder_47 | 0.005 | 220 | 0 (0.00%) | 1.293 / 2.285 / 3.183 | False |
| raw_state_11 | raw_state_11 | 0.000 | 249 | 0 (0.00%) | 0.492 / 0.744 / 0.896 | True |
| raw_state_29 | raw_state_29 | 0.000 | 229 | 1 (0.44%) | 0.517 / 0.817 / 1.609 | True |
| raw_state_47 | raw_state_47 | 0.015 | 214 | 0 (0.00%) | 0.525 / 0.778 / 0.958 | True |

Live paired results across 2880 segments (120 Div B 6v6 + 120 Div A 11v11 per arm; `fixed` = `left_overload`, play `2`):

| Arm | Shots | Same-Poss xG | Turnovers | Possession | Official Goals | Non-Native Switch Frac | Episode Reward |
|---|---|---|---|---|---|---|---|
| native | 0.446 [0.350, 0.546] | 0.019 [0.015, 0.024] | 0.971 [0.854, 1.096] | 0.144 [0.129, 0.159] | 0.050 [0.025, 0.079] | 0.000 [0.000, 0.000] | -0.433 [-0.697, -0.190] |
| native_repeat | 0.442 [0.346, 0.554] | 0.018 [0.014, 0.023] | 0.888 [0.792, 0.987] | 0.157 [0.135, 0.180] | 0.033 [0.008, 0.067] | 0.000 [0.000, 0.000] | -0.599 [-0.881, -0.304] |
| fixed | 0.387 [0.308, 0.471] | 0.014 [0.011, 0.018] | 0.962 [0.854, 1.075] | 0.132 [0.116, 0.150] | 0.025 [0.013, 0.037] | 0.000 [0.000, 0.000] | -0.573 [-0.765, -0.396] |
| pretrained_11 | 0.263 [0.200, 0.329] | 0.011 [0.009, 0.014] | 0.883 [0.763, 1.004] | 0.178 [0.165, 0.192] | 0.042 [0.021, 0.062] | 0.073 [0.069, 0.077] | -0.538 [-0.743, -0.355] |
| pretrained_29 | 0.433 [0.350, 0.525] | 0.019 [0.015, 0.024] | 0.888 [0.804, 0.971] | 0.139 [0.125, 0.153] | 0.083 [0.054, 0.117] | 0.099 [0.092, 0.107] | -0.238 [-0.475, -0.014] |
| pretrained_47 | 0.325 [0.275, 0.375] | 0.014 [0.011, 0.016] | 0.792 [0.688, 0.896] | 0.163 [0.142, 0.184] | 0.050 [0.025, 0.075] | 0.050 [0.044, 0.056] | -0.334 [-0.571, -0.103] |
| random_encoder_11 | 0.388 [0.308, 0.463] | 0.018 [0.014, 0.023] | 0.917 [0.800, 1.025] | 0.134 [0.116, 0.152] | 0.050 [0.029, 0.075] | 0.009 [0.007, 0.012] | -0.421 [-0.676, -0.174] |
| random_encoder_29 | 0.392 [0.342, 0.442] | 0.019 [0.017, 0.022] | 0.925 [0.821, 1.038] | 0.153 [0.136, 0.168] | 0.050 [0.025, 0.079] | 0.012 [0.009, 0.014] | -0.414 [-0.631, -0.181] |
| random_encoder_47 | 0.325 [0.229, 0.433] | 0.015 [0.009, 0.021] | 0.900 [0.808, 0.992] | 0.156 [0.136, 0.176] | 0.050 [0.025, 0.079] | 0.055 [0.049, 0.062] | -0.353 [-0.601, -0.112] |
| raw_state_11 | 0.483 [0.371, 0.613] | 0.023 [0.017, 0.031] | 0.896 [0.763, 1.038] | 0.161 [0.142, 0.179] | 0.063 [0.025, 0.104] | 0.052 [0.046, 0.058] | -0.355 [-0.637, -0.059] |
| raw_state_29 | 0.421 [0.325, 0.525] | 0.020 [0.015, 0.026] | 0.858 [0.771, 0.950] | 0.128 [0.114, 0.142] | 0.033 [0.008, 0.062] | 0.027 [0.024, 0.030] | -0.545 [-0.815, -0.295] |
| raw_state_47 | 0.425 [0.346, 0.508] | 0.020 [0.016, 0.025] | 0.908 [0.767, 1.050] | 0.149 [0.131, 0.166] | 0.033 [0.008, 0.062] | 0.009 [0.008, 0.011] | -0.450 [-0.633, -0.256] |

Paired 95% session-bootstrap contrasts (`pretrained` = 3-seed mean of `ac_tactical`):

| Contrast | Shots | Same-Poss xG | Turnovers | Possession | Official Goals | Episode Reward |
|---|---|---|---|---|---|---|
| `ac_tactical` - pooled `native` | -0.103 [-0.209, -0.010] | -0.004 [-0.008, -0.000] | -0.075 [-0.162, +0.013] | +0.010 [-0.004, +0.022] | +0.017 [-0.006, +0.039] | +0.146 [-0.042, +0.344] |
| `ac_tactical` - `fixed` (`left_overload`) | -0.047 [-0.119, +0.026] | +0.000 [-0.004, +0.005] | -0.108 [-0.240, +0.035] | +0.027 [+0.009, +0.045] | +0.033 [+0.012, +0.056] | +0.203 [-0.006, +0.414] |
| `ac_tactical` - `random_encoder` | -0.028 [-0.086, +0.033] | -0.003 [-0.006, +0.001] | -0.060 [-0.172, +0.058] | +0.012 [-0.001, +0.025] | +0.008 [-0.014, +0.029] | +0.026 [-0.191, +0.256] |
| `ac_tactical` - `raw_state` | -0.103 [-0.178, -0.031] | -0.006 [-0.011, -0.003] | -0.033 [-0.138, +0.078] | +0.014 [+0.003, +0.025] | +0.015 [-0.001, +0.033] | +0.080 [-0.067, +0.240] |

Parallel live inference telemetry (`workers=3`):

| Arm | Eligible Calls | Fallbacks | Fallback Rate | Live p50 / p95 / p99 (ms) |
|---|---:|---:|---:|---|
| pretrained_11 | 2121 | 18 | 0.849% | 2.027 / 3.179 / 5.049 |
| pretrained_29 | 2036 | 18 | 0.884% | 2.030 / 3.184 / 5.463 |
| pretrained_47 | 2043 | 26 | 1.273% | 2.030 / 3.408 / 5.981 |
| random_encoder_11 | 2053 | 18 | 0.877% | 2.017 / 3.248 / 5.007 |
| random_encoder_29 | 2111 | 19 | 0.900% | 2.052 / 3.241 / 5.032 |
| random_encoder_47 | 2060 | 13 | 0.631% | 2.044 / 3.108 / 4.442 |
| raw_state_11 | 2117 | 5 | 0.236% | 0.826 / 1.393 / 2.770 |
| raw_state_29 | 2053 | 4 | 0.195% | 0.818 / 1.354 / 2.804 |
| raw_state_47 | 2109 | 5 | 0.237% | 0.817 / 1.366 / 2.592 |

## Reproduction

- Stage 19A: `python -m ssl_levjepa.structured_play_ablation --run outputs/issue17_conservative_v1 --output outputs/issue19_stage19a_ablation`
- Stage 19B v2: `python -m ssl_levjepa.ac_tactical_stage1 --data outputs/issue17_conservative_v1/packed_round3 --stage1-data outputs/issue17_conservative_v1/stage1_expanded_data --passive-stage1 outputs/issue17_conservative_v1/stage1_expanded --coverage-slates outputs/issue17_conservative_v1/coverage_slates --output outputs/issue19_stage19b_ac_stage1_v2 --epochs 80`
- Stage 19C: `python -m ssl_levjepa.tactical_play_sweep --run outputs/issue17_conservative_v1 --ac-stage1 outputs/issue19_stage19b_ac_stage1_v2 --output outputs/issue19_stage19c_sweep`
- Stage 19D qualification & live eval: `python -m ssl_levjepa.tactical_live_eval --stage qualification ...` followed by `--stage live ...`
- Report generation: `python -m ssl_levjepa.tactical_report --output docs/results`
