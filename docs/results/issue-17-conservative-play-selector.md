# Issue #17 Conservative Play Selector

Gate 17A **failed**. Gate 17B **failed**. Isolated 11v11 timing and fallback qualification **passed**.

## Stage 1

The compact 26-feature encoder trained for 100 epochs in each of three seeds. The state corpus contained 784 simulator episodes and 0 public match episodes.

Training used width 96, 4 heads, feedforward size 256, and preloaded batches of 256. It used cosine decay from learning rate 0.001, regularization weight 0.1, and kinematic auxiliary loss weight 0.25. The JSON includes the per-epoch curves.

The public archive contained 82,317 filtered observations from 6 matches and 0 windows at the required exact 20 Hz cadence.

Forecast errors are in meters. Each cell pairs the pretrained and matched random encoder.

| Seed | Arena | Ball RMSE (trained / random) | Lane RMSE (trained / random) | Trained min latent std |
|---|---|---|---|---|
| 11 | DIV_B | 0.9561 / 1.3283 | 0.0453 / 0.0539 | 0.7915 |
| 11 | DIV_A | 1.0649 / 1.5129 | 0.0627 / 0.0693 | 0.8002 |
| 29 | DIV_B | 0.9331 / 1.3125 | 0.0460 / 0.0540 | 0.7958 |
| 29 | DIV_A | 1.0532 / 1.5206 | 0.0636 / 0.0681 | 0.8659 |
| 47 | DIV_B | 0.9316 / 1.3894 | 0.0458 / 0.0554 | 0.8336 |
| 47 | DIV_A | 1.0298 / 1.4966 | 0.0627 / 0.0701 | 0.7440 |

The retrospective checkpoint check uses the same validation episodes. The 100-epoch checkpoints remained the TD initializers.

| Earlier checkpoint | Seeds passing every Stage-1 check | Smallest arena latent std |
|---|---|---|
| 80 | 3/3 | 0.7581 |
| 90 | 2/3 | 0.7443 |

The same readout protocol also scored Round-2 validation episodes, with the readouts fit on Round-1 training data. These episodes were collected with a different behavior policy.

| Checkpoint epoch | Seeds passing all checks on Round 2 | Smallest arena latent std |
|---|---|---|
| 80 | 2/3 | 0.7453 |
| 100 | 2/3 | 0.7420 |

The follow-up fit on all three rounds used 2,100 training and 252 validation episodes and **passed** the Stage-1 checks, with a minimum latent standard deviation of 0.7603. It retains the original model and epoch schedule. More episodes also give more optimizer updates at the same epoch count. The paired live policies use the original Round-1 initializers.


## Sticky exploration and conservative fitting

| Round | Train episodes | Train transitions | Validation episodes | Validation transitions | Train selector fallbacks | Retried captures |
|---|---|---|---|---|---|---|
| 1 | 700 | 21,000 | 84 | 2,520 | 0/0 | 1 |
| 2 | 700 | 21,000 | 84 | 2,520 | 191/5100 | 0 |
| 3 | 700 | 21,000 | 84 | 2,520 | 138/5066 | 0 |

Round 1 used uniform exploration. Rounds 2 and 3 used the previous round’s pretrained Q scorer with Boltzmann exploration. Each sampled play lasted three or four 500 ms ticks unless referee stoppage cleared the hold. During a hold, the fitted Q target and CQL penalty use the one available action. Each split retained whole simulator sessions.

Only 15,070 of 63,000 training ticks (23.9%) had a choice between legal plays with no active hold. The training data recorded 75 official goals, 99 conceded goals, and 617 ticks with positive shot xG in the reward. The total transition count includes forced actions and therefore overstates the number of opportunities to learn a play comparison.

The final CQL sweep consumed 4.44 hours of training wall time. The FQE model fitted training transitions and scored validation starts to select alpha and margin. The selected FQE estimates can be optimistic because the same validation data drove selection. FQE uses the logged previous play and remaining hold at each observed state. It does not simulate the states or hold histories that an alternative action would create. The independently scheduled live comparison measures executed tactical performance.

| Arm | CQL alpha | Margin | Validation TD | Validation FQE | ONNX max abs error | 11v11 p99 (ms) | Isolated fallbacks |
|---|---|---|---|---|---|---|---|
| pretrained_11 | 0.1 | 0.025 | 0.04515 | -0.08871 | 3.58e-06 | 1.782 | 0/222 |
| random_encoder_11 | 1.0 | 0.0 | 0.04389 | -0.06513 | 7.15e-07 | 2.387 | 0/233 |
| raw_state_11 | 0.3 | 0.075 | 0.04285 | -0.10065 | 4.47e-07 | 0.841 | 0/223 |
| pretrained_29 | 0.1 | 0.025 | 0.04398 | -0.11632 | 2.62e-06 | 1.748 | 0/228 |
| random_encoder_29 | 0.1 | 0.0 | 0.04387 | -0.04788 | 5.96e-07 | 2.395 | 0/238 |
| raw_state_29 | 0.3 | 0.075 | 0.04210 | -0.11077 | 4.47e-07 | 0.808 | 0/241 |
| pretrained_47 | 0.1 | 0.025 | 0.04386 | -0.00648 | 3.16e-06 | 1.804 | 0/214 |
| random_encoder_47 | 0.1 | 0.025 | 0.04307 | -0.03636 | 7.15e-07 | 1.861 | 0/257 |
| raw_state_47 | 0.1 | 0.025 | 0.04231 | -0.03050 | 3.87e-07 | 0.780 | 0/251 |

For each pretrained seed, the table counts the tested settings that beat the selected control on both validation TD loss and FQE. It includes the zero-penalty ablation.

| Seed | Against random encoder | Against raw state |
|---|---|---|
| 11 | 0/20 | 0/20 |
| 29 | 0/20 | 0/20 |
| 47 | 0/20 | 0/20 |

The expanded Stage-1 checkpoints **failed** Gate 17B in a separate TD sweep on the same transitions, with the original matched controls.

| Seed | Original pretrained TD | Expanded pretrained TD | Original pretrained FQE | Expanded pretrained FQE |
|---|---|---|---|---|
| 11 | 0.04515 | 0.04447 | -0.08871 | -0.11684 |
| 29 | 0.04398 | 0.04538 | -0.11632 | -0.12420 |
| 47 | 0.04386 | 0.04681 | -0.00648 | -0.11701 |

## Decision-boundary TD ablation

All nine arms used a fixed CQL weight of 0.1 for 80 epochs. The pretrained arms used the expanded encoder checkpoints. Training took 1.17 hours on the RTX 3060. Training accrued rewards until the next tick with a free choice or the end of the segment and applied TD and CQL only at free choices. The reward spans had a median of 1.5 seconds and a p95 of 6.0 seconds. The latent objective still used the full trajectories. Checkpoint selection and FQE used the original validation targets and held-out sessions.

The matched decision-boundary comparison **failed** the Gate 17B inequalities. The live evaluation uses the original sweep.

| Arm | All-tick TD | Decision-boundary TD | All-tick FQE | Decision-boundary FQE |
|---|---:|---:|---:|---:|
| pretrained_11 | 0.04450 | 0.04722 | -0.11699 | -0.12420 |
| random_encoder_11 | 0.04343 | 0.04409 | -0.06760 | -0.12420 |
| raw_state_11 | 0.04285 | 0.04418 | -0.10226 | -0.12420 |
| pretrained_29 | 0.04538 | 0.04848 | -0.12420 | -0.12420 |
| random_encoder_29 | 0.04387 | 0.04463 | -0.04788 | -0.07641 |
| raw_state_29 | 0.04199 | 0.04284 | -0.11265 | -0.11636 |
| pretrained_47 | 0.04681 | 0.05349 | -0.11701 | -0.12420 |
| random_encoder_47 | 0.04307 | 0.04390 | -0.03636 | -0.07063 |
| raw_state_47 | 0.04231 | 0.04346 | -0.03050 | 0.02838 |

The table counts changes from the legal active or native reference at the selected margin across 1,836 free validation choices.

| Model family | Seed 11 | Seed 29 | Seed 47 |
|---|---:|---:|---:|
| pretrained | 0 | 0 | 0 |
| random_encoder | 0 | 1463 | 850 |
| raw_state | 0 | 42 | 1064 |

On the same 89 informative pairs from the eight-second outcome pilot, the fraction of predicted Q differences with the same direction as the realized return difference was:

| Model family | Seed 11 | Seed 29 | Seed 47 |
|---|---:|---:|---:|
| pretrained | 43.8% | 48.3% | 44.9% |
| random_encoder | 47.2% | 50.6% | 46.1% |
| raw_state | 47.2% | 51.7% | 48.3% |

## Raw-state path with frozen encoder features

The pretrained and random arms both kept a trainable raw-state path and added the same scaled frozen-encoder input to the value head. Both used the original TD horizon, reward, training corpus and validation sessions. All arms ran 80 epochs at CQL alpha 0.1. Training took 0.90 hours on the RTX 3060.

The matched fixed-alpha comparison **failed** the Gate 17B inequalities. These checkpoints have a separate validation ledger. The original live table below uses the registered checkpoints from the full sweep.

| Arm | Validation TD | Validation FQE | Margin | Validation overrides | Replay-order agreement |
|---|---:|---:|---:|---:|---:|
| pretrained_11 | 0.04196 | -0.12174 | 0.075 | 17 | 46.1% |
| random_encoder_11 | 0.04050 | -0.06734 | 0.025 | 640 | 50.6% |
| raw_state_11 | 0.04285 | -0.10226 | 0.150 | 10 | 52.8% |
| pretrained_29 | 0.04235 | -0.04550 | 0.025 | 730 | 56.2% |
| random_encoder_29 | 0.04217 | -0.04692 | 0.025 | 863 | 51.7% |
| raw_state_29 | 0.04199 | -0.11265 | 0.075 | 80 | 49.4% |
| pretrained_47 | 0.04244 | -0.11583 | 0.025 | 920 | 57.3% |
| random_encoder_47 | 0.04243 | -0.08057 | 0.025 | 672 | 43.8% |
| raw_state_47 | 0.04231 | -0.03050 | 0.025 | 809 | 48.3% |

An always-native ordering would agree on 43/89 informative replay pairs. Each pair still compares one realized rollout per action.


## Training with paired play advantages

The auxiliary objective used 28 state-matched training layouts. Each alternative's label was its discounted return relative to the mean native return, averaged over the original and repeated slates. The labels measure a short intervention followed by native control. A Huber loss on Q differences had weight 0.15 on every 16th training batch. The base TD objective, frozen-encoder comparison, and evaluation protocol stayed fixed. Training took 0.91 hours on the RTX 3060.

The three-seed comparison **failed** the Gate 17B inequalities.

| Arm | TD | TD change | FQE | FQE change | Validation overrides | Replay-order agreement |
|---|---:|---:|---:|---:|---:|---:|
| pretrained_11 | 0.04200 | +0.00004 | -0.11762 | +0.00412 | 19 | 48.3% |
| random_encoder_11 | 0.04056 | +0.00005 | -0.06249 | +0.00485 | 703 | 55.1% |
| raw_state_11 | 0.04294 | +0.00009 | -0.10633 | -0.00408 | 17 | 47.2% |
| pretrained_29 | 0.04232 | -0.00003 | -0.04098 | +0.00452 | 763 | 52.8% |
| random_encoder_29 | 0.04218 | +0.00001 | -0.03675 | +0.01017 | 924 | 47.2% |
| raw_state_29 | 0.04205 | +0.00007 | 0.03792 | +0.15057 | 781 | 46.1% |
| pretrained_47 | 0.04245 | +0.00001 | -0.11092 | +0.00491 | 947 | 53.9% |
| random_encoder_47 | 0.04241 | -0.00003 | -0.07993 | +0.00063 | 680 | 48.3% |
| raw_state_47 | 0.04239 | +0.00008 | -0.03599 | -0.00549 | 838 | 47.2% |

## Hysteresis in the training bootstrap

The bootstrap action used the logged active play as its reference and kept the existing hysteresis rule with a fixed training margin of 0.075. The value head still used the ordinary three-tick target horizon. The validation checkpoint loss and deployment margin sweep stayed fixed. Training took 0.96 hours on the RTX 3060.

The matched comparison **failed** the Gate 17B inequalities.

| Arm | TD | TD change | FQE | FQE change | Validation overrides | Replay-order agreement |
|---|---:|---:|---:|---:|---:|---:|
| pretrained_11 | 0.04214 | +0.00018 | -0.12420 | -0.00246 | 0 | 52.8% |
| random_encoder_11 | 0.04070 | +0.00020 | -0.07976 | -0.01242 | 781 | 49.4% |
| raw_state_11 | 0.04288 | +0.00004 | -0.09259 | +0.00967 | 131 | 56.2% |
| pretrained_29 | 0.04254 | +0.00018 | -0.05419 | -0.00869 | 783 | 48.3% |
| random_encoder_29 | 0.04237 | +0.00020 | -0.05607 | -0.00915 | 901 | 46.1% |
| raw_state_29 | 0.04223 | +0.00024 | -0.00281 | +0.10984 | 823 | 44.9% |
| pretrained_47 | 0.04267 | +0.00023 | -0.12420 | -0.00837 | 0 | 57.3% |
| random_encoder_47 | 0.04255 | +0.00012 | -0.08100 | -0.00043 | 777 | 46.1% |
| raw_state_47 | 0.04276 | +0.00045 | -0.04261 | -0.01211 | 830 | 50.6% |

On the original fixed reference checkpoints, applying the training margin changed 75.2%–82.5% of the bootstrap actions with multiple legal choices in the held-out traces.


In the preliminary 11v11 timing trial, p99 was 3.23 ms with the existing scorer and 3.68 ms with reused ONNX input buffers. The same graph and layout seeds were used in both runs while the GPU sweep continued. The formal trial uses the existing scorer.


## Live results

Each arm ran 240 fresh 20-second segments, half 6v6 and half 11v11. Initial kinematics agreed across all arms on 240/240 layout seeds. The fixed-play control was native_auto.

Cells show the per-segment mean followed by the 95% session-bootstrap interval. The switch fraction uses adjacent open-play ticks and counts changes into a non-native play.

| Arm | Shots | Same-possession xG | Turnovers | Possession share | Official goals | Non-native switch fraction |
|---|---|---|---|---|---|---|
| native | 0.408 [0.367, 0.454] | 0.018 [0.015, 0.020] | 0.888 [0.758, 1.008] | 0.141 [0.127, 0.154] | 0.063 [0.037, 0.092] | 0.000 [0.000, 0.000] |
| native_repeat | 0.367 [0.283, 0.450] | 0.017 [0.013, 0.021] | 0.858 [0.750, 0.967] | 0.144 [0.125, 0.163] | 0.046 [0.017, 0.079] | 0.000 [0.000, 0.000] |
| fixed | 0.425 [0.350, 0.504] | 0.019 [0.015, 0.024] | 0.946 [0.867, 1.021] | 0.142 [0.126, 0.160] | 0.046 [0.021, 0.075] | 0.000 [0.000, 0.000] |
| pretrained_11 | 0.438 [0.325, 0.587] | 0.017 [0.013, 0.022] | 0.838 [0.742, 0.938] | 0.156 [0.138, 0.175] | 0.042 [0.017, 0.067] | 0.014 [0.011, 0.016] |
| pretrained_29 | 0.392 [0.338, 0.446] | 0.018 [0.015, 0.021] | 0.842 [0.725, 0.967] | 0.145 [0.132, 0.158] | 0.050 [0.025, 0.079] | 0.003 [0.001, 0.005] |
| pretrained_47 | 0.442 [0.275, 0.692] | 0.015 [0.012, 0.017] | 0.837 [0.733, 0.938] | 0.139 [0.124, 0.153] | 0.054 [0.029, 0.079] | 0.025 [0.022, 0.028] |
| random_encoder_11 | 0.321 [0.229, 0.417] | 0.015 [0.010, 0.020] | 0.775 [0.692, 0.858] | 0.162 [0.142, 0.180] | 0.029 [0.013, 0.050] | 0.053 [0.045, 0.061] |
| random_encoder_29 | 0.433 [0.342, 0.537] | 0.018 [0.014, 0.023] | 0.808 [0.708, 0.912] | 0.140 [0.123, 0.156] | 0.063 [0.033, 0.096] | 0.041 [0.036, 0.045] |
| random_encoder_47 | 0.367 [0.308, 0.425] | 0.012 [0.010, 0.014] | 0.871 [0.754, 0.983] | 0.141 [0.125, 0.157] | 0.042 [0.021, 0.067] | 0.023 [0.020, 0.027] |
| raw_state_11 | 0.408 [0.292, 0.562] | 0.016 [0.012, 0.019] | 0.812 [0.713, 0.917] | 0.149 [0.129, 0.170] | 0.058 [0.033, 0.083] | 0.016 [0.014, 0.019] |
| raw_state_29 | 0.404 [0.329, 0.479] | 0.020 [0.016, 0.023] | 0.992 [0.846, 1.146] | 0.149 [0.133, 0.163] | 0.050 [0.017, 0.088] | 0.008 [0.006, 0.010] |
| raw_state_47 | 0.367 [0.296, 0.437] | 0.016 [0.012, 0.020] | 0.833 [0.763, 0.912] | 0.147 [0.127, 0.168] | 0.054 [0.025, 0.087] | 0.054 [0.050, 0.058] |

The archived issue #15 traces were recounted using the same switch metric. The earlier figure of 2,058 refers to delivered pretrained non-native selections. The fractions below pool eligible adjacent ticks within each family across seeds. The two campaigns used different starts and training, so this is a descriptive comparison.

| Learned family | Issue #15 | Issue #17 |
|---|---:|---:|
| pretrained | 959/2,549 (37.6%) | 247/19,444 (1.3%) |
| random_encoder | 775/2,591 (29.9%) | 708/19,662 (3.6%) |
| raw_state | 895/2,388 (37.5%) | 476/19,981 (2.4%) |

Pretrained minus the mean of Native and Native Repeat was +0.036 shots per segment (95% paired session interval -0.045 to +0.133).

| Matched learned control | Pretrained shot difference | 95% paired session interval |
|---|---:|---:|
| random_encoder | +0.050 | [-0.024, +0.138] |
| raw_state | +0.031 | [-0.067, +0.143] |

The shot intervals include zero against the mean of the native replicates and against each matched learned control. This experiment leaves the tactical benefit uncertain.

During the parallel live evaluation, there were 72 fallbacks in 18,653 eligible calls (0.39%). The highest per-arm p99 was 4.06 ms. The isolated qualification above used one simulator.

Simulator trajectories can diverge after identical starting kinematics. Native Repeat measures that variability under the same layout schedule. The absolute difference between the native replicates was 0.042 shots per segment. The JSON includes arena and seed results and per-episode telemetry.

## Fixed-play counterfactual audit

All six fixed plays matched at reset on 40/40 validation layouts and had identical first-decision histories on 0/40. At the final observation before the first decision, the largest robot displacement from the native rollout had a median of 0.504 m and a maximum of 1.343 m across layouts. The fixed-play cohort supports a comparison over matched reset layouts. Ranking alternative plays from one decision state requires a replay that also reproduces the predecision state.

## Fitted Q estimates and live returns

The value audit used the first 15 seconds of each original live segment and discount 0.97. The fitted evaluator used only the original training data. For each learned model, the audit reproduced the original validation estimate before evaluating the actual live starting observation. The fitted evaluator still uses logged hold histories in its training transitions.

| Arm | FQE at live start | Realized live return | 95% interval on realized return |
|---|---:|---:|---:|
| native | -0.140 | -0.157 | [-0.289, -0.028] |
| native_repeat | -0.139 | -0.246 | [-0.390, -0.102] |
| fixed | -0.139 | -0.163 | [-0.248, -0.077] |
| pretrained_11 | -0.100 | -0.241 | [-0.371, -0.111] |
| pretrained_29 | -0.131 | -0.202 | [-0.318, -0.080] |
| pretrained_47 | -0.028 | -0.201 | [-0.297, -0.107] |
| random_encoder_11 | -0.079 | -0.318 | [-0.442, -0.197] |
| random_encoder_29 | -0.061 | -0.157 | [-0.255, -0.054] |
| random_encoder_47 | -0.049 | -0.233 | [-0.330, -0.148] |
| raw_state_11 | -0.114 | -0.229 | [-0.399, -0.083] |
| raw_state_29 | -0.123 | -0.274 | [-0.384, -0.154] |
| raw_state_47 | -0.042 | -0.296 | [-0.396, -0.204] |

Across the nine learned policies, FQE was higher than realized return by +0.158 on average (95% paired session interval +0.099 to +0.218). The relative ordering agreed for 18/36 policy pairs when evaluated at live starts and for 18/36 on the original validation estimates. The first play matched the delivered play on 2,880/2,880 starts. The ordering compares point estimates.

On the original validation logs, 47–52 episodes matched a learned policy's first decision. At five seconds, the logged action propensities gave effective sample sizes from 0.00 to 2.24. At 15 seconds, no policy matched a full logged action prefix. A sequential importance-weighted correction would have very little logged support after the first few decisions.

The uncertainty intervals resample paired live sessions. They describe rollout variation. The Gate 17B comparison still uses the registered held-out validation estimates.

## Decision-to-decision fitted Q

This estimator fits only at free play choices. It discounts the rewards accrued during the hold and any intervening forced-native ticks, then bootstraps at the next free choice. For starts with a forced prefix, the comparison includes the observed prefix rewards. Training data, frozen live policies and realized live returns are shared with the tick-level audit.

| Estimator | Mean FQE minus live return | 95% paired interval | Agreements among 36 live policy orderings |
|---|---:|---:|---:|
| Tick-level | +0.158 | [+0.099, +0.218] | 18 |
| Decision-to-decision | -0.013 | [-0.073, +0.049] | 15 |

Using the decision-level validation estimates in a sensitivity check, 0/6 seed-control comparisons meet both the original Bellman-loss inequality and the alternative FQE inequality. The registered gate remains based on the original evaluation.

## Bellman error on common terminal targets

The audit scored the logged action on the last three decision ticks of each validation episode. The 756 targets span 42 sessions and include 118 free choices and 374 nonzero reward targets. Every head saw the same observed reward target, with zero bootstrap. The registered Bellman gate uses the full validation horizon.

| Sweep | Lower pretrained loss | Interval favors pretrained | Interval favors control |
|---|---:|---:|---:|
| Original sweep | 0/6 | 0/6 | 5/6 |
| Expanded encoder | 0/6 | 0/6 | 5/6 |
| Decision-boundary training | 0/6 | 0/6 | 6/6 |
| Raw state plus frozen features | 2/6 | 1/6 | 0/6 |
| Paired replay supervision | 2/6 | 1/6 | 0/6 |

The intervals resample validation sessions. The comparisons are exploratory.

## Candidate coverage on fresh simulator starts

The registered cohort scheduled 240 layouts across 60 simulator sessions. The sparse fit sees one balanced random alternative per training state. The full fit sees all five alternatives. Both fits use the same training states, frozen features, ridge penalty, and two native returns per layout as the reference. The full fit uses five times as many alternative outcomes, so this comparison measures the effect of collecting those extra outcomes.

| Qualified split and arena | Layouts | Sessions |
|---|---:|---:|
| test/DIV_A | 24 | 6 |
| test/DIV_B | 24 | 6 |
| train/DIV_A | 72 | 18 |
| train/DIV_B | 72 | 18 |
| validation/DIV_A | 24 | 6 |
| validation/DIV_B | 24 | 6 |

| Seed | Frozen input | Sparse test pair agreement | Full test pair agreement | Full minus sparse selected return (95% CI) |
|---|---|---:|---:|---:|
| 11 | raw_state | 46.4% | 48.8% | -0.230 [-0.386, -0.061] |
| 11 | random_encoder | 52.2% | 51.4% | +0.162 [-0.136, +0.472] |
| 11 | pretrained | 47.0% | 48.6% | -0.078 [-0.593, +0.327] |
| 29 | raw_state | 49.9% | 48.8% | -0.107 [-0.282, +0.012] |
| 29 | random_encoder | 51.6% | 54.6% | +0.187 [-0.037, +0.483] |
| 29 | pretrained | 46.3% | 49.0% | -0.094 [-0.361, +0.144] |
| 47 | raw_state | 49.9% | 48.8% | -0.065 [-0.244, +0.133] |
| 47 | random_encoder | 48.4% | 55.9% | +0.175 [+0.019, +0.351] |
| 47 | pretrained | 52.3% | 47.3% | -0.111 [-0.192, -0.031] |

| Seed | Full pretrained minus native | Full pretrained minus play mean | Full pretrained minus raw state | Full pretrained minus random encoder |
|---|---:|---:|---:|---:|
| 11 | +0.028 [-0.308, +0.378] | -0.187 [-0.470, +0.025] | +0.123 [-0.110, +0.357] | -0.220 [-0.422, -0.021] |
| 29 | -0.157 [-0.407, +0.042] | -0.371 [-0.646, -0.118] | -0.061 [-0.315, +0.188] | -0.458 [-0.790, -0.139] |
| 47 | -0.156 [-0.426, +0.095] | -0.370 [-0.621, -0.139] | -0.060 [-0.245, +0.135] | -0.281 [-0.499, +0.003] |

Intervals resample whole held-out sessions within each arena. Selected return uses the observed 12-second branch for the probe's top action, with the assigned alternative released after two seconds. This is a replay ranking experiment. Gate 17B uses multi-step TD and off-policy FQE from the registered validation protocol.

## Recorded warm-up qualification

An opt-in overlay recorded and replayed native actuator commands through the 80-tick warm-up. The probe used stable bot ID hashes, a seeded pathfinder and ordered pass sampling. The first segment used native decisions and the replay used one scheduled fixed play for two seconds. Both arenas had the same number of pairs for each fixed play.

Physics histories matched on 120/120 pairs. The tracked observations, roles, native action records and game state jointly matched on 120/120. The first action was eligible in both segments on 120/120 pairs. Each pair represents one native and one fixed-play execution. Parity is measured on the logged decision state.

Across 240 two-second segments, the shot count was 1 and the official goal count was 0. That horizon qualified replay parity. It provided too few scoring events to use as a tactical-value target.

## Eight-second paired outcome pilot

On 120 new layout pairs, the intervention lasted up to four decision ticks and ended early at referee stoppage. Both branches used native choices for the remaining six seconds. Recorded decision-state checks passed on 120/120 pairs, and 100 replay branches actually executed a non-native play.

Differences are pooled across the five alternative plays. The intervals resample the two sessions within each arena and assigned play. All scheduled alternative-play pairs enter the estimates. The native-repeat contrasts are in the JSON.

| Outcome | Branch minus native | 95% interval |
|---|---:|---:|
| return | +0.1719 | [-0.0265, +0.3711] |
| shots | -0.0100 | [-0.0600, +0.0400] |
| goals | +0.0100 | [+0.0000, +0.0200] |
| turnovers | -0.0500 | [-0.1600, +0.0600] |
| same_possession_xg | -0.0006 | [-0.0023, +0.0012] |
| possession_share | -0.0056 | [-0.0260, +0.0155] |

Across all pairs including native repeats, the original and replay branches recorded 22 and 22 shots and 1 and 2 official goals, respectively.

The original ONNX models also ranked native against the assigned alternative. Of 100 comparable alternative-play pairs, 89 had an absolute undiscounted return difference above 0.01. The model agreement fractions below are descriptive because each action was executed once per layout.

| Model family | Seed 11 | Seed 29 | Seed 47 |
|---|---:|---:|---:|
| pretrained | 51.7% | 52.8% | 57.3% |
| random_encoder | 48.3% | 47.2% | 44.9% |
| raw_state | 57.3% | 50.6% | 48.3% |

This outcome pilot measures short interventions. The learned policies and Gate 17B are evaluated in the conservative TD sweep above.

## Full-slate outcome probe

Each layout supplied all six plays and an extra native run after one recorded warm-up. Each non-native play lasted up to two seconds and native control continued until 12 seconds. 48/48 layouts matched on the logged predecision state and action delivery. The qualified train, validation and test splits contained 32, 8 and 8 layouts from separate simulator sessions.

The 336 segments produced 89 shots and 7 official goals. The absolute difference between the two native discounted returns had median 0.034 and p95 3.238. The target subtracts the mean of those two returns from each alternative's single rollout. Ridge fits and normalization used the training layouts only. The 2 independent test sessions make the ordering estimates exploratory.

| Input | Test RMSE | Play-order agreement |
|---|---:|---:|
| play_mean | 1.185 | 43.5% |
| raw_state | 1.147 | 57.4% |
| random_encoder_11 | 1.492 | 57.4% |
| pretrained_11 | 1.774 | 42.6% |
| random_encoder_29 | 1.469 | 50.4% |
| pretrained_29 | 1.489 | 47.0% |
| random_encoder_47 | 1.476 | 54.8% |
| pretrained_47 | 1.378 | 49.6% |

A separate comparison left each of the 8 training sessions out in turn and kept the original validation and test layouts out of the analysis. It fixed the encoder kernel weight at 0.25.

| Input | Out-of-fold RMSE | Play-order agreement |
|---|---:|---:|
| raw_state | 1.698 | 46.8% |
| raw_plus_random_11 | 1.603 | 47.7% |
| raw_plus_pretrained_11 | 1.467 | 47.5% |
| raw_plus_random_29 | 1.704 | 45.9% |
| raw_plus_pretrained_29 | 1.520 | 44.4% |
| raw_plus_random_47 | 1.677 | 44.6% |
| raw_plus_pretrained_47 | 1.517 | 47.5% |

## Repeatability of play outcomes

Each full training slate ran again in a fresh simulator session. 28/32 layouts matched on the recorded decision state and action delivery within and across sessions. The table uses those matched layouts. Play pairs tied in both runs were excluded, and an asymmetric tie contributed half credit. The intervals resample sessions within arena.

| Outcome | Informative play pairs | Direction agreement | 95% interval |
|---|---:|---:|---:|
| discounted_return | 415 | 68.7% | [62.9%, 75.4%] |
| same_possession_xg | 181 | 62.7% | [51.5%, 75.4%] |
| shots | 169 | 61.2% | [51.4%, 73.8%] |
| goals | 20 | 62.5% | [50.0%, 75.0%] |
| turnovers | 300 | 66.0% | [60.2%, 71.8%] |

## Reproduction

Use the play_rollout build, conservative_campaign, multi_arena_stage1, train_play pack, conservative_sweep, conservative_live, and conservative_report entry points in ssl_levjepa. Record round 1, train Stage 1, fit the first behavior policy, record and fit round 2, record round 3, run the final sweep, qualify isolated inference, and run the paired live comparison. Fixed-play selection uses a separate validation schedule and can run during Stage 1. Pass the archived issue #15 live directory to `conservative_report --prior-live` to reproduce the switch comparison.

For the recorded warm-up qualification, build with `play_rollout build --reproducible-warmup` and run `conservative_replay` against that build. Put its output in `warmup_replay/qualification_cli` under the run directory.

Use `conservative_replay --follow-up` for the longer observation schedule and save it under `warmup_replay/follow_up`. Use `--sweep` with the original final sweep to reproduce the Q ordering audit.

Use `conservative_sweep --phase final --epochs 80 --decision-boundary` with the expanded Stage-1 checkpoints and packed Round-3 corpus. Save the run under `fit_decision_boundary`.

Run `conservative_slate collect` on the repeatable warm-up build into `complete_slates`. Use `conservative_slate probe` with the expanded Stage-1 checkpoints and write `complete_slates/frozen_probe.json`.

Run `conservative_slate supplement-probe` with the same data and checkpoints to write `complete_slates/supplement_probe.json`.

Run `conservative_sweep --phase final --epochs 80 --raw-skip` with the expanded Stage-1 checkpoints and packed Round-3 corpus under `fit_raw_skip`.

Pack the matched training targets with `conservative_slate pack-advantages`. Then repeat the raw-state sweep with `--paired-supervision` pointing to that data. Save the result under `fit_paired_replay`.

Repeat the raw-state sweep with `--hysteresis-bootstrap` and save it under `fit_hysteresis_bootstrap`.

Use `conservative_value_audit --bootstrap-margin` to write `bootstrap_margin_mechanism.json` from the original raw-state comparison.

Run `conservative_value_audit --run … --output …` against the original artifacts to produce `fqe_live_audit.json` in the run directory.

Use `conservative_value_audit --decision-boundary` to generate `fqe_decision_audit.json` with the same archived inputs.

Use `conservative_value_audit --terminal-targets` to write `common_terminal_audit.json` from the saved sweep checkpoints.

Use `conservative_slate collect --repeat-training` to capture the same training layouts in a new directory. Run `conservative_slate measure-repeatability` with both datasets.

Run `conservative_slate collect --cohort coverage` under `coverage_slates`. Use `conservative_slate coverage-probe` with the expanded encoder to write `coverage_probe.json`.
