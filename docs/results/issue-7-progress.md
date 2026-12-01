# Issue #7 experiment progress

The archived 500-layout cohort contains 472 matched starts with native support and at least one legal alternative. The original five-action requirement retained 139 starts. Wing coverage rises from 14/100 to 78/100 and direct-free-kick coverage from 7/85 to 80/85. The archived collector could provide labels for 139 complete slates. It did not execute the newly eligible alternatives.

The compact CUDA smoke checks passed for both objective weights after fixing the BF16 auxiliary decoder. The three-seed, two-arm experiment uses 12 epochs, batch 256, preloaded data and the same frozen probes. The compact export passed PyTorch/ONNX parity with a maximum absolute difference of 5.96e-8 across two development inputs.

The corrected full-model live run completed 200 scheduled starts, with 195 eligible decisions and zero deadlines or worker failures. Full decision p50/p95/p99 was 1.342/2.044/2.850 ms. The result passes the 3.5 ms gate and misses the 2.5 ms target. An earlier capture was rejected because the Java scorer used an all-legal mask. The fixed scorer uses the recorded candidate legality and was rerun on the same 200-start schedule.

The variable-mask path preserves native legality and limits Stage-2 objectives, pairwise concordance and validation gate selection to assigned legal actions. A fresh four-layout simulator smoke retained every layout, with zero assignment mismatches. A CPU backward pass on those records produced finite losses and gradients for all three model arms. The full suite passes 113 tests. The Stage-2 pilot remains conditional on the three issue gates.
