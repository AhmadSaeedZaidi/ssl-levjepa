# Issue 11 — Action grounding in the compact support scorer

**Both offline gates failed for every factor and seed.** Across all 21 new runs, no pretrained variant reached the issue thresholds or consistently outperformed its matched random encoder. The campaign stopped after the offline analysis. The dynamic pre-trigger implementation, new simulator rollouts, ONNX parity checks, and live deadline evaluation were skipped under the issue's gate rule.

[Complete offline metrics and artifact checksums](issue-11-action-grounding.json) · [PR #10 pilot report](issue-9-stage2-pilot.md)

## Fixed-corpus protocol

The experiment used the original 1,231 training and 306 validation layouts, with the same ordered validation IDs for every arm. The packed pilot also contains 78 locked layouts whose tensors were excluded. Each ablation ran for eight epochs at batch size 16, with seeds 11, 29, and 47 and checkpoint selection by validation loss. The random encoder used the same architecture and factor as the pretrained encoder. Geometry was also applied to the raw-state control. The other two factors operate on a latent encoder or its outputs, so they reuse the archived raw-state control.

| Factor | Change from the archived baseline |
| --- | --- |
| Latent difference loss | Add weight-1 SmoothL1 on candidate-minus-native predicted latent deltas at each horizon. Detach the target deltas and mask illegal actions and padded entities. |
| Waypoint geometry | Append nearest defender distance, defender clearance along the ball-to-waypoint segment, distance to attacking goal center, and nearest teammate distance excluding the ball holder and controlled runner. All inputs come from the last causal frame. |
| Low-LR encoder unfreeze | Allow the context encoder to update at 1.5e-5, 5% of the head learning rate, and update the target encoder by EMA at 0.996. |

## Archived action grounding

The native descriptor stayed fixed. Zero offsets removed displacement and its norm from each alternative while retaining its action ID. Shuffling cyclically reassigned descriptors among legal alternatives on layouts with at least two. The target encoder always received the recorded future for the original action. The report uses the mean per-layout action-to-native errors so layouts with more legal alternatives receive equal weight.

Each condition gives predicted native-relative latent RMS L2 and tactical-value standard deviation across legal candidates. The target RMS L2 is measured against the same native future under all perturbations.

| Seed | Intact latent / value spread | Zeroed latent / value spread | Shuffled latent / value spread | Target latent RMS L2 |
| --- | --- | --- | --- | --- |
| 11 | 0.185 / 0.00275 | 0.082 / 0.00125 | 0.185 / 0.00275 | 8.744 |
| 29 | 0.142 / 0.00676 | 0.091 / 0.00455 | 0.142 / 0.00676 | 8.613 |
| 47 | 0.389 / 0.01720 | 0.208 / 0.01065 | 0.389 / 0.01720 | 8.644 |

Intact descriptors lowered latent error against the shuffle for seeds 11 and 47, while zeroing increased accuracy for those same seeds. Every shuffled value interval crossed zero. Zeroing produced a clear value improvement for seed 11. The evidence supports weak action grounding: even where the model responds to offsets, intact candidate identity does not reliably improve tactical-value prediction. The raw latent scales are descriptive because the original absolute-latent loss uses normalized targets. Recorded target differences also reflect rollout variation.

The reported GT-Zero gaps subtract the intact native-relative squared prediction error from the perturbed error. A positive value favors the intact descriptor. The paired 95% intervals resample layouts 4,000 times, using all 306 layouts for zeroing and the 273 with at least two legal alternatives for shuffling. They describe uncertainty within this validation set, with no independent simulation-session inference.

## Offline ablations

Each cell reports **pretrained / random encoder / raw state**. Concordance is measured over legal pairs with different observed outcomes, giving half credit for predicted ties. Pair counts and perturbation gaps for every run are available in the metrics file.

| Factor | Seed | Defender displacement | Lane opening | Composite value | Same-possession shot | Gates 11A / 11B |
| --- | ---: | --- | --- | --- | --- | --- |
| PR #10 | 11 | 0.520 / 0.490 / 0.512 | 0.504 / 0.507 / 0.448 | 0.474 / 0.518 / 0.494 | 0.449 / 0.517 / 0.494 | — |
| PR #10 | 29 | 0.505 / 0.534 / 0.507 | 0.500 / 0.493 / 0.495 | 0.506 / 0.550 / 0.486 | 0.506 / 0.551 / 0.494 | — |
| PR #10 | 47 | 0.462 / 0.499 / 0.523 | 0.513 / 0.507 / 0.498 | 0.466 / 0.446 / 0.494 | 0.506 / 0.455 / 0.483 | — |
| Latent difference loss | 11 | 0.520 / 0.499 / 0.512 | 0.497 / 0.509 / 0.448 | 0.486 / 0.526 / 0.494 | 0.478 / 0.528 / 0.494 | Fail / Fail |
| Latent difference loss | 29 | 0.501 / 0.532 / 0.507 | 0.500 / 0.493 / 0.495 | 0.502 / 0.534 / 0.486 | 0.517 / 0.556 / 0.494 | Fail / Fail |
| Latent difference loss | 47 | 0.472 / 0.493 / 0.523 | 0.512 / 0.514 / 0.498 | 0.474 / 0.474 / 0.494 | 0.500 / 0.444 / 0.483 | Fail / Fail |
| Waypoint geometry | 11 | 0.492 / 0.518 / 0.512 | 0.470 / 0.491 / 0.500 | 0.446 / 0.482 / 0.482 | 0.438 / 0.494 / 0.528 | Fail / Fail |
| Waypoint geometry | 29 | 0.505 / 0.534 / 0.512 | 0.503 / 0.505 / 0.498 | 0.498 / 0.538 / 0.474 | 0.494 / 0.534 / 0.489 | Fail / Fail |
| Waypoint geometry | 47 | 0.509 / 0.519 / 0.506 | 0.513 / 0.496 / 0.493 | 0.442 / 0.562 / 0.474 | 0.461 / 0.522 / 0.494 | Fail / Fail |
| Low-LR encoder unfreeze | 11 | 0.460 / 0.502 / 0.512 | 0.518 / 0.534 / 0.448 | 0.490 / 0.534 / 0.494 | 0.545 / 0.545 / 0.494 | Fail / Fail |
| Low-LR encoder unfreeze | 29 | 0.509 / 0.526 / 0.507 | 0.517 / 0.486 / 0.495 | 0.522 / 0.546 / 0.486 | 0.551 / 0.545 / 0.494 | Fail / Fail |
| Low-LR encoder unfreeze | 47 | 0.491 / 0.504 / 0.523 | 0.491 / 0.501 / 0.498 | 0.454 / 0.502 / 0.494 | 0.506 / 0.461 / 0.483 | Fail / Fail |

- **Latent difference loss.** Intact descriptors improved latent error against the shuffled case for seeds 11 and 47, as in the archive. No seed showed a clear positive value gap. Mean composite concordance moved from 0.482 to 0.487.
- **Waypoint geometry.** No seed showed a clear positive gap for either endpoint under either perturbation. Mean composite concordance fell to 0.462, and the pretrained arm trailed matched random on composite and same-possession shot for every seed.
- **Low-LR encoder unfreeze.** Mean pretrained shot concordance rose from 0.487 to 0.534, with seed scores of 0.545, 0.551, and 0.506. It tied matched random on seed 11 and led on the other two. The best composite score was 0.522, and the only clear perturbation gap was latent error against shuffling for seed 47.

Gate 11A requires a positive 95% lower bound for both latent and tactical-value error gaps against both perturbations. Gate 11B requires at least 0.65 for defender displacement and lane opening and 0.58 for composite value and same-possession shot, with pretrained ahead of matched random on all four endpoints. A single factor must clear both gates across all three seeds to unlock simulator work.

## History shift and engineering checks

The packed pilot had zero position changes and zero reported speed across all 16 causal ticks for every training and validation layout. In contrast, all 9,600 Stage-1 training and 1,200 Stage-1 validation episodes had at least one position change in their first 16 archived frames. This establishes a difference in observed motion between the corpora. Unfreezing on the static pilot tests adaptation to its inputs. A dynamic-versus-static performance comparison requires paired data with both kinds of histories.

All 117 Python unit tests passed. The Java geometry helper matched the Python fixture. With 13 entities over 20,000 timed calls after warm-up, the standalone helper measured 0.0008 ms p50, 0.0013 ms p95, and 0.0031 ms p99. These timings cover geometry calculation in isolation. The metrics file includes epoch timing, PyTorch peak reserved memory, and checkpoint and prediction hashes. The output arrays and checkpoints are preserved under the local campaign directory.

The 21 training jobs took 652 seconds in total on the RTX 3060, measured inside the training process through validation artifact generation. Peak PyTorch reserved memory was 140 MiB. All 21 saved prediction files matched on validation layout IDs, scenario families, legal candidate masks, and rollout labels.

These are validation diagnostics after checkpoint selection. The locked split and new simulator sessions provide no evidence in this report. The composite value is a fixed combination of same-possession shot, a geometric shot-quality proxy, turnover, and lane opening. Concordance on this sum measures how well the model ranks that proxy on recorded alternatives. Each same-possession shot comparison uses a single observed outcome per candidate, so the campaign cannot estimate how much label ordering would change across repeated starts. The four-feature Java helper was checked independently of the live scoring path.

A subsequent experiment can estimate label repeatability on a small set of matched starts with repeated executions of the same actions. That would help determine which candidate targets justify another ranking experiment and whether a paired static-versus-dynamic history comparison is worth collecting.

## Reproduction

Run from the repository root in the project's Python environment, with the issue #9 packed corpus and checkpoints available. Create the campaign parent directory first. The ablation output directory must be a fresh path.

```text
python -m ssl_levjepa.support_grounding --data outputs/issue9_counterfactual_v1/packed --training outputs/issue9_stage2_v1 --output outputs/issue11_action_grounding_v1/baseline.json
python -m ssl_levjepa.support_grounding_campaign --data outputs/issue9_counterfactual_v1/packed --stage1 outputs/issue9_compact_stage1_v1 --baseline outputs/issue11_action_grounding_v1/baseline.json --output outputs/issue11_action_grounding_v1/ablations
python -m unittest discover -s tests -v
```
