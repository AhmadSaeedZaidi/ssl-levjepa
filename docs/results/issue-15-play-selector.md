# Issue 15 — Closed-loop Sumatra play selection

**The play selector met the isolated latency target. Pretrained TD-JEPA did not improve on native Sumatra in the 360-segment live comparison.** The pretrained policies scored zero goals in 90 segments, and the two native controls scored seven in 60. The pretrained mean differences were −0.083 shots per segment and −0.0080 same-possession xG, with 95% intervals that crossed zero. All three learned families averaged 0.333 shots per segment.

[Full experiment metrics](issue-15-play-selector.json) · [Portable ONNX contract](../PLAY_SELECTOR_ONNX_SPEC.md) · [Prior waypoint study](issue-13-dynamic-snr.md)

## Strategy integration

Each team's selector refreshes every 500 ms. It changes the ranking of viable native offensive actions and the priority and scoring of native support behaviors. The native control leaves both unchanged. Sumatra still governs candidate viability, the support role caps, the referee, and the skill execution. Forced native actions retain priority. Referee stoppages restrict selection to native. This changes the behavior of the attacking unit throughout a play window.

The same packer represents the ball and up to 22 robots. Arena-scale channels supplement normalized XY and metric velocities and distances. Python tests cover mirror and mask invariants on all seven registered configurations. A separate Python–Java parity fixture exercised both attacking directions for each configuration.

## Behavioral leverage and latency

The active-referee smoke completed all 50 starts. Recycle mode's equal-arena averages differed from native by −0.30 shots per segment (95% episode-bootstrap interval −0.50 to −0.10) and −0.47 m in the attacking team's lateral centroid (−0.81 to −0.14 m). The mean possession share differed by +3.5 percentage points (−12.5 to +19.7). The Division B recycle starts showed 34% contact share versus 16% under native, while the Division A comparison was 22% versus 34%. That arena split and the wide interval leave the overall possession effect uncertain. Press/shoot produced 0.75 shots per 11v11 segment versus 0.00 for native, with four and five starts respectively. These contrasts are descriptive. All fixed runs kept their scheduled play at every eligible 2 Hz decision and selected native on ineligible ticks. The median longest eligible streak ranged from 9.75 to 15 seconds across the five non-native plays. Goal counts and all six profiles by arena are in the metrics. The smoke recorded an official Division A goal under central attack.

Embedded 11v11 selection measured **1.09 / 1.65 / 2.31 ms p50 / p95 / p99**, with **0 fallbacks in 639 eligible calls**. Causal preparation p99 was 0.77 ms, and p99 over the summed preparation and selection compute was 2.82 ms.

The smoke used independent 15-second starts assigned in advance to fixed plays under active refereeing. Each arena contributed 25 starts with four or five starts per play. Smoke intervals resample episodes within the arena and play. This small experiment tests whether the selector moves the metrics while leaving match-level effectiveness to the live study.

The Java host prepared features 10 ms before each scheduled decision. Selection latency covers submission, ONNX Q inference, and legal argmax. Preparation is measured separately. The same trace also reports their summed active computation time. The integration uses a 5 ms fallback deadline and keeps the previous benchmark's 2.5 ms p99 threshold for selection itself.

## Data and training

The mixed-roster corpus contains **140 training and 56 validation episodes**, with **4,200 and 1,680 transitions**, respectively. All 196 initial histories contained positional motion. Training and validation covered 14 and 7 independent simulator sessions. Eligible decisions use 0.70 uniform exploration over six plays with native retained as the remaining 0.30. The local trace bundle preserves play choices, propensities, and source timestamps.

Each transition records the causal 16-frame state, valid and legal masks, selected play, exploration propensity, next 16-frame state and termination flag. Rewards combine signed ball progression ×0.4, open-lane clearance gain ×0.1, attacking shot-quality proxy ×1, turnover ×−0.25 and opponent shot ×−0.5. The clearance proxy measures one open ball-to-ally segment. Progress and lane gain require continuous open play across both ends of the window. The 100 Hz referee trace separates possession and turnover labels at stoppages. Reward components and source hashes are retained with the packed dataset.

The pretrained and random Entity-JEPA arms share the width-96 architecture, low-rate backbone updates, three-step Double-DQN targets at discount 0.97, next-scene prediction and VICReg. The raw-state control fits the same Q target using pooled state features and a small MLP. The training and validation sessions are disjoint. Horizontal reflection augments training and exchanges the two wing-play IDs. The validation TD loss selects each checkpoint. This offline objective follows the logged behavior through intermediate steps and can be biased when learned and logged plays differ.

| Training arm | Seed | Best validation TD loss | Max export error | Wall time | Peak reserved |
| --- | ---: | ---: | ---: | ---: | ---: |
| pretrained | 11 | 0.01223 | 2.92e-06 | 0.66 min | 334 MiB |
| random_encoder | 11 | 0.01127 | 5.36e-07 | 0.67 min | 334 MiB |
| raw_state | 11 | 0.01152 | 3.58e-07 | 0.18 min | 334 MiB |
| pretrained | 29 | 0.01412 | 2.98e-06 | 0.65 min | 334 MiB |
| random_encoder | 29 | 0.01188 | 5.96e-07 | 0.65 min | 334 MiB |
| raw_state | 29 | 0.01039 | 3.87e-07 | 0.18 min | 334 MiB |
| pretrained | 47 | 0.01302 | 4.29e-06 | 0.65 min | 334 MiB |
| random_encoder | 47 | 0.01135 | 5.96e-07 | 0.66 min | 334 MiB |
| raw_state | 47 | 0.01141 | 3.58e-07 | 0.18 min | 334 MiB |

## Twenty-second live segments

The independent 60-segment fixed validation selected **left_overload**.

| Policy | Shots | Same-possession xG | Turnovers | Possession share | Goals |
| --- | ---: | ---: | ---: | ---: | ---: |
| Native Sumatra | 0.633 | 0.0254 | 0.867 | 19.5% | 0.200 |
| Native Repeat | 0.200 | 0.0120 | 0.800 | 11.0% | 0.033 |
| Validation-selected fixed | 0.300 | 0.0100 | 0.833 | 11.6% | 0.067 |
| Raw-state TD-MLP (seed mean) | 0.333 | 0.0101 | 0.678 | 14.8% | 0.033 |
| Random TD-JEPA (seed mean) | 0.333 | 0.0107 | 1.000 | 12.6% | 0.033 |
| Pretrained TD-JEPA (seed mean) | 0.333 | 0.0108 | 0.922 | 12.8% | 0.000 |

Each cell below gives the difference from the mean of the two native controls and its 95% session-bootstrap interval.

| Learned arm | Shots | Same-possession xG | Turnovers | Possession (pp) | Goals |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pretrained TD-JEPA (seed mean) | -0.083 [-0.206, +0.039] | -0.0080 [-0.0165, +0.0003] | +0.089 [-0.150, +0.333] | -2.5 [-6.5, +0.7] | -0.117 [-0.183, -0.067] |
| Random TD-JEPA (seed mean) | -0.083 [-0.233, +0.061] | -0.0081 [-0.0159, -0.0006] | +0.167 [-0.050, +0.389] | -2.7 [-4.2, -1.1] | -0.083 [-0.156, -0.011] |
| Raw-state TD-MLP (seed mean) | -0.083 [-0.267, +0.094] | -0.0087 [-0.0194, +0.0012] | -0.156 [-0.411, +0.106] | -0.5 [-3.9, +2.6] | -0.083 [-0.133, -0.033] |

The fixed policy was selected by arena-balanced mean reward from a separate fixed-policy validation cohort. Each of the 12 live arms received fresh starts in both arenas. Starts used identical generation rules, with random assignment to arm within session blocks. They represent independent rollouts from a common distribution. The live run used two workers and capped each JVM at four active processors across all arms. A separate development segment under five overlapping simulators showed two deadline fallbacks in 22 eligible decisions and motivated the concurrency cap. The 8,000-draw bootstrap resamples five session blocks within each arena while keeping each block's arm results together.

Shots require a native shot-classified kick. Same-possession xG sums an uncalibrated geometric proxy within continuous possession, and possession share is uncontested robot contact during open play divided by all scheduled time. Goals use the game-controller scoreboard. The live cohort uses symmetric 6v6 and 11v11 rosters. Results on asymmetry and 8v8 are limited to collection, packing, and held-out export inputs.

Live inference had 21 fallbacks across 7,840 eligible calls (0.27%) and a per-arm p99 range of 2.28–4.54 ms. Pretrained seed 29 had the highest fallback rate at 0.78%. The delivered non-native selections totaled 2,058 for pretrained, 1,568 for random, and 1,812 for raw state across the three seeds per family. Native and Native Repeat themselves differed by 0.433 shots per segment. With ten session blocks and sparse goals, the live estimates apply to this short-segment protocol. The smoke establishes differences in shot and spatial behavior, with possession effects still uncertain. Per-seed and per-arena metrics, official goals, and source checksums are included in the results JSON.

## Reproduction

Build the overlay using the pinned Sumatra runtime, Java 21, Lombok and the private SSL Game Controller. Use the artifacts and capture schedules in the full metrics to verify inputs and outputs.

1. Use `python -m ssl_levjepa.play_rollout build` to compile the native integration. Use `play_rollout capture` for the fixed 25-start smoke cohorts IDs 63000–63024 in Division B and 63600–63624 in Division A, with 15 seconds and `--play -2`. Shadow the compact ONNX scorer in Division A.
2. Run `python -m ssl_levjepa.play_campaign collect` for the registered mixed-roster data, then `python -m ssl_levjepa.train_play pack`.
3. Run `python -m ssl_levjepa.train_play campaign` with the three matching archived compact Stage-1 checkpoints, 20 epochs and batch size 64. This exports and verifies all nine variants.
4. Run `python -m ssl_levjepa.play_evaluation --stage fixed`, then repeat with `--stage live` and pass the fixed selection and nine exports.
5. Run `python -m unittest discover -s tests -v`.
