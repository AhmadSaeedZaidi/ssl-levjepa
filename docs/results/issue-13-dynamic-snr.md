# Issue 13 — Dynamic support intervention repeatability

**Gate 13A failed.** All 1,250 dynamic histories contained motion. Every dynamic layout repeat matched at reset, and zero of 250 matched when the action began. The campaign ended at the repeatability audit, before scaled collection, Stage-2 training, ONNX export, or live policy evaluation.

[Full audit metrics](issue-13-dynamic-snr.json) · [Previous action-grounding results](issue-11-action-grounding.md)

## Protocol

Both conditions used the same 50 development layouts, IDs 30000–30049, with 20 open-midfield transitions, 13 central presses, nine wing overloads, and eight direct free kicks. For each condition, five independent JVM and private referee processes each replayed all five scheduled candidate actions from every layout. Action order was seeded and held constant across repeats. Layouts were outside the train, validation, locked-test, and live ranges.

| Condition | Causal history | Maximum override duration |
| --- | --- | ---: |
| A — Static | Native AI starts during HALT. Robot commands are held idle through the decision. | 600 ms |
| B — Dynamic | After the acknowledged referee release, native commands run for 80 physics ticks. The decision uses 16 observations at 20 Hz, ending 10 ms before the action. | 1,300 ms |

The 600 ms static condition follows the issue specification. The older probe's default expiry is 800 ms and stays in place for existing callers. Sumatra still rechecks waypoint legality each tick and may change the selected robot's role, so the maximum duration can exceed actual exposure. Both conditions reuse the prior defender and lane labels measured at +1 second and the shot horizon of +2.5 seconds. The audit changes pre-trigger motion and override duration together, so their individual effects are unresolved.

## Parity and intervention delivery

| Measurement | A — Static | B — Dynamic |
| --- | ---: | ---: |
| Causal histories with positional motion | 0/1,250 | 1,250/1,250 |
| Layout repeats matching all action starts immediately after reset | 250/250 | 250/250 |
| Layout repeats matching across all five action starts | 250/250 | 0/250 |
| Between-repeat pairs matching all five action starts | 500/500 | 0/500 |
| Fully comparable repeat pairs with legal actions | 470/500 | 0/500 |
| Assigned non-native trials | 695 | 604 |
| Applied waypoint ticks, p50 / p95 / max | 50 / 60 / 60 | 51.5 / 130 / 130 |

All 250 dynamic layout repeats diverged by the first sampled history frame, 760 ms before the action. The median maximum separation from native at the trigger was 0.394 m for the most displaced robot, while the median ball separation was zero. The recorded native Math RNG state still matched at the trigger in 245 of 250 dynamic layout repeats. The 1,300 ms cap extended the upper tail of waypoint exposure, while median applied time rose only from 500 to 515 ms.

Across independently restarted action trials, a matching state means equality of the existing timestamped kinematic hash at 1e-4 quantization. Repeatability additionally requires an identical tracked observation, causal history, target prefix, game context, selected robot, candidate slate, and at least two legal actions. The state match and the availability of repeatability estimates are evaluated separately.

## Outcome repeatability

| Outcome | Static concordance [layout-bootstrap 95% CI] | Informative action-pair comparisons | Dynamic concordance |
| --- | ---: | ---: | ---: |
| Defender displacement | 0.554 [0.523, 0.588] | 2,960 | Unavailable |
| Lane opening | 0.574 [0.534, 0.617] | 1,848 | Unavailable |
| Same-possession shot | 0.504 [0.478, 0.540] | 462 | Unavailable |
| Composite value | 0.535 [0.495, 0.589] | 684 | Unavailable |

Each comparison asks whether two independent repeats rank a pair of legal actions the same way. A tie in one repeat receives half credit. Pairs tied in both repeats are excluded. The margins are 1e-6 in label units and 0.01 for composite value. The 4,000-draw bootstrap resamples layouts, keeping the repeat pairs within each layout together. This measures agreement between two single-rollout labels. A predictor of expected outcomes can have different accuracy. Static shot ordering contributed informative pairs on only 17 layouts.

The dynamic intervention would have needed at least 98% trigger parity and at least 0.65 concordance on both dense targets, while improving on static. A larger waypoint or a second runner at the same trigger would leave the already observed pre-trigger divergence in place, so the optional C intervention was skipped.

Sumatra's pinned snapshot loader restores ball and robot kinematics and referee setup after resetting the agent, world predictor, and simulator. It does not restore a warmed AI decision state. The smallest follow-up is a 10-layout branch-replay qualification that starts all actions from a common recorded warm-up, then checks physics, tracked observations, role identity, and candidate legality at the trigger before collecting outcomes. Replaying commands can address physical divergence, with the AI-state checks still needed.

The two initial dynamic captures timed out at 46 and 47 complete layouts under the static runtime budget. They were excluded. Complete retries used the same schedule with a longer timeout. The raw traces, protocol hashes, runtime logs, and controller configuration remain under `outputs/issue13_dynamic_snr_v1`. All 120 Python unit tests passed.

## Reproduction

Use the pinned Sumatra distribution, a JDK 21 installation, Lombok 1.18.38, and the private SSL Game Controller binary used by the previous pilot. The audit bundle records checksums and timing for each accepted capture. From the repository root, run:

```text
python -m ssl_levjepa.support_snr capture --output outputs/issue13_dynamic_snr_v1/audit --java PATH_TO_JAVA --lombok PATH_TO_LOMBOK --controller PATH_TO_CONTROLLER --workers 4
python -m ssl_levjepa.support_snr audit --captures outputs/issue13_dynamic_snr_v1/audit --output outputs/issue13_dynamic_snr_v1/audit_metrics.json
python -m unittest discover -s tests -v
```
