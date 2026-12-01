# Issue #7 experiment progress

The archived 500-layout cohort contains 472 matched starts with native support and at least one legal alternative. The original five-action requirement retained 139 starts. Wing coverage rises from 14/100 to 78/100 and direct-free-kick coverage from 7/85 to 80/85. The archived collector could provide labels for 139 complete slates. It did not execute the newly eligible alternatives.

The compact CUDA smoke checks passed for both objective weights after fixing the BF16 auxiliary decoder. The three-seed, two-arm experiment uses 12 epochs, batch 256, preloaded data and the same frozen probes. Training and the 200-start full-model live timing run are in progress. The compact export passed PyTorch/ONNX parity with a maximum absolute difference of 5.96e-8 across two development inputs. Its 1.48 ms p99 was measured outside Sumatra and excludes the live decision path.

The variable-mask path preserves native legality and only uses assigned legal actions for Stage-2 objectives, pairwise concordance and validation gate selection. A real four-layout pack/verify smoke is queued behind the latency capture. The full suite passes 113 tests. The Stage-2 pilot remains conditional on the three issue gates.
