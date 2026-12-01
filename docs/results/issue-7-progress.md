# Issue #7 compact support experiments

The 200-start latency gate and the variable legal-action coverage gate passed. The post-training latency replication reached 2.149 ms p99 with zero deadline fallbacks. Neither compact Stage-1 arm passed the representation gate, so the conditional Stage-2 pilot was not launched. Full measurements, checks, and checkpoint hashes are in [the results JSON](issue-7-compact-ablation.json).

The archived 500-layout cohort contains 472 matched starts with native support and at least one legal alternative. The original five-action requirement retained 139 starts. Wing coverage rises from 14/100 to 78/100 and direct-free-kick coverage from 7/85 to 80/85. The archived collector could provide labels for 139 complete slates. It did not execute the newly eligible alternatives.

The compact CUDA smoke checks passed for both objective weights after fixing the BF16 auxiliary decoder. The three-seed, two-arm experiment uses 12 epochs, batch 256, preloaded data and the same frozen probes. The compact export passed PyTorch/ONNX parity with a maximum absolute difference of 5.96e-8 across two development inputs.

The corrected full-model live run completed 200 scheduled starts, with 195 eligible decisions and zero deadlines or worker failures. Full decision p50/p95/p99 was 1.342/2.044/2.850 ms. The result passes the 3.5 ms gate and misses the 2.5 ms target. An earlier capture was rejected because the Java scorer used an all-legal mask. The fixed scorer uses the recorded candidate legality and was rerun on the same 200-start schedule.

The variable-mask path preserves native legality and limits Stage-2 objectives, pairwise concordance and validation gate selection to assigned legal actions. A fresh four-layout simulator smoke retained every layout, with zero assignment mismatches. A CPU backward pass on those records produced finite losses and gradients for all three model arms. The full suite passes 113 tests. The Stage-2 pilot remains conditional on the three issue gates.

## Compact training

All six RTX 3060 runs completed 3,600 optimizer steps. They processed 8,151–9,022 training windows/sec, 9.07–9.97× the corresponding archived base runs. Width, batch size, and preloading changed together in this throughput comparison. The table reports the frozen validation probes for 1,200 episodes, including 32 shot positives.

| Arm | Seed | 1 s ball RMSE (m) | Lane RMSE (m) | Shot log loss | Minimum latent SD | Effective rank / 96 |
|---|---:|---:|---:|---:|---:|---:|
| Pure | 11 | 0.970 | 0.025743 | 0.075769 | 0.652 | 0.217 |
| Pure | 29 | 0.970 | 0.026195 | 0.075049 | 0.650 | 0.224 |
| Pure | 47 | 0.976 | 0.025461 | 0.075137 | 0.646 | 0.227 |
| Aux 0.25 | 11 | 0.957 | 0.025771 | 0.075998 | 0.676 | 0.189 |
| Aux 0.25 | 29 | 0.956 | 0.025710 | 0.078714 | 0.592 | 0.195 |
| Aux 0.25 | 47 | 0.953 | 0.025707 | 0.077130 | 0.637 | 0.203 |

All six runs improved the ball forecast over matched compact random initializations. Auxiliary shaping improved ball RMSE over pure JEPA on each seed. Every run missed the 0.75 minimum latent SD and trailed the kinematic checkpoint's 0.927 m ball RMSE. Only pure seed 47 matched or improved the old lane benchmark of 0.025625 m. The archived base models had 0.945–0.963 m ball RMSE. Their throughput and probe metrics, the three compact random controls, and persistence and constant-velocity forecasts are included in the JSON.

| Ball motion at decision time | Episodes | Pure RMSE, seeds 11/29/47 (m) | Aux RMSE, seeds 11/29/47 (m) | Kinematic RMSE (m) |
|---|---:|---|---|---:|
| Stationary, ≤0.1 m/s | 696 | 0.896 / 0.892 / 0.895 | 0.888 / 0.894 / 0.889 | 0.924 |
| Slow, >0.1–1 m/s | 385 | 0.843 / 0.831 / 0.855 | 0.849 / 0.848 / 0.821 | 0.818 |
| Fast, >1 m/s | 119 | 1.578 / 1.613 / 1.596 | 1.515 / 1.486 / 1.537 | 1.226 |
| Airborne, >0.05 m | 49 | 1.798 / 1.852 / 1.859 | 1.689 / 1.711 / 1.757 | 1.443 |

Airborne episodes overlap the speed groups. The largest error gaps versus the older checkpoint occur for fast and airborne balls.

## Full-path timing

The warmed timing run used compact random weights, two ONNX Runtime threads, version-5 development layouts 1604–1803, and the actual legal slate at each intervention. The simulator shared the machine with training during the capture.

| Component | p50 (ms) | p95 (ms) | p99 (ms) |
|---|---:|---:|---:|
| Candidate generation | 0.046 | 0.118 | 0.265 |
| Feature packing | 0.046 | 0.099 | 0.138 |
| Worker and gate | 1.214 | 1.753 | 2.727 |
| Post-inference safety and execution | 0.031 | 0.077 | 0.153 |
| Full decision | 1.342 | 2.044 | 2.850 |

All 195 eligible decisions returned a score, with 174 override statuses and 21 native-score statuses. Five starts were ineligible. These timings measure a compact scoring graph in the live simulator using an untrained tooling policy.

A second completed capture repeated the same 200 layouts, ONNX graph, Java compiler inputs, warm-up, and scoring protocol without concurrent training. All 195 eligible decisions again scored, with five ineligible starts and zero deadline fallbacks. Full decision latency was **1.326/1.648/2.149 ms** at p50/p95/p99. The 2.5 ms target was met on this repeat. The original 2.850 ms p99 remains the primary gate measurement. The full component breakdown for both runs is in the JSON. An earlier interrupted repetition preserved 105 raw records and is excluded from the timing summaries.

## Verification artifacts

The archived raw artifacts are under the Git-ignored `outputs/ac_ejepa_campaign/` directory in the original checkout. `issue7_compact_ablation_v1/` contains per-seed training telemetry, checkpoint hashes, and frozen-probe predictions. `issue7_forecast_all_seeds_v1/report.json` records probe alignment and motion-regime metrics. `issue7_compact_live200_v2/` and `issue7_compact_live200_idle_v2/` contain the two complete timing captures, simulator logs, and protocols. `issue7_legal_subset_pack_v1/verification.json` and `issue7_masked_stage2_backward_smoke.json` record the variable-mask checks.

Run the unit suite with `python -m unittest discover -s tests -v`. The local verification log is `issue7_rebased_pr_tests.log`. Regenerate the summary with `python -m ssl_levjepa.compact_ablation_report --artifacts <campaign-output-directory> --output <new-json-file>`. Use `--latency-replication <completed-run-directory>` to include the second timing capture.
