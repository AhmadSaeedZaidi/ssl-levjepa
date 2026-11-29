# Copy-Paste `/goal` Prompt for Your Local Agent (RTX 3060 12GB Machine)

Copy everything below the divider and paste it into your local agent inside `ssl-levjepa`.

---

/goal

## Mission
Complete the **Action-Conditioned, Value-Guided Entity-JEPA (AC-EJEPA)** off-ball support ("Coerce & Attack") pipeline in `ssl-levjepa` and achieve a **statistically significant, multi-seed live tactical victory over native Sumatra** within `<5 ms` inference latency.

The core Python modules and unit tests are already scaffolded in the repository:
- `src/ssl_levjepa/ac_ejepa.py` (EntityJEPAEncoder + EMA target + StackelbergPredictor + TacticalValueHead + losses + ONNX export)
- `src/ssl_levjepa/counterfactual_data.py` (paired counterfactual shard schema, strict `verify_counterfactual_corpus`, `CounterfactualDataset`, `cmdragons_heuristic_policy`)
- `src/ssl_levjepa/ac_ejepa_train.py` (Stage-1 / Stage-2 training CLI + `smoke` mode)
- `src/ssl_levjepa/tactical_live_audit.py` (includes `conditional_eligible_delta` for eligibility-parity auditing)
- `docs/JEPA_Beat_Sumatra_Master_Plan.md` (full technical specification)

## Hardware & Discipline
- **GPU:** Local RTX 3060 12GB (`bf16` + `--compile`).
- **CPU:** Local multi-core CPU for Sumatra JVM shards (leave 2–4 threads free when GPU training runs in parallel).
- **Mandatory smoke first:** Run `python -m unittest discover -s tests -v` and `python -m ssl_levjepa.ac_ejepa_train smoke --device cuda` before any long run.
- **Persistent log:** Update `outputs/ac_ejepa_campaign/PROGRESS.md` after every phase with exact commands, git SHA, runtime, metrics, and go/no-go status.

## Non-Negotiable Invariants
1. Strict causality: 16 real 20 Hz history ticks ending $\ge 10\text{ ms}$ before $t_0$.
2. Zero split leakage across `train`, `validation`, `locked_test`, and `live_eval`.
3. `state_hash_match >= 98%` across paired counterfactual arms and `<1%` eligibility spread across live arms.
4. Always run all 6 matched controls: `Native`, `Native Repeat`, `Fixed CMDragons Heuristic`, `Raw-State MLP`, `Random-Encoder AC-EJEPA`, and `Pretrained AC-EJEPA` (3 seeds: `11, 29, 47`).
5. Target `<2.0 ms p99` latency and `<0.5%` deadline fallbacks via batched ONNX Runtime.

## Execution Phases
- **Phase 0:** Implement balanced 4-family `TacticalStarts.java` v2, `SupportTrial.java`, `SupportPolicy.java` ($K=5$ actions with safety clearance), exact-tick state-hash logging, and fast ONNX Runtime bridge. Pass Gate 0 (`state_hash_match >= 98%`, `<2.0 ms p99`, `0%` fallbacks on 200 starts).
- **Phase 1:** Add Stage-1 CLI runner in `ac_ejepa_train.py` over existing 12k Sumatra episodes + public 2025 SSL match logs (`TrackerCoverage.java`). Train 3 seeds (`11, 29, 47`) on RTX 3060. Pass Gate 1 (no collapse, `min_dim_std > 0.8`, probe beats prior kinematic-RMSE checkpoint).
- **Phase 2:** Generate 6k–10k paired counterfactual layouts ($K=5$) locally, pass `verify_counterfactual_corpus`, run Stage-2 `ac_ejepa_train.py stage2` across 3 seeds × all learned variants, export ONNX, and run paired live eval. Pass Gate 2 (beats Native + Random Encoder on all 3 seeds).
- **Phase 3:** Collect 5k–8k Round-2 on-policy DAgger counterfactuals, unfreeze encoder at `encoder_lr_scale=0.03`, re-export ONNX, and run final locked `2,400+` layout evaluation with `tactical_live_audit.py`. Pass Gate 3 (`95% session-bootstrap CI > 0` vs. mean Native Sumatra, non-inferior turnovers, `<0.5%` fallbacks) and write `outputs/ac_ejepa_campaign/FINAL_REPORT.md`.
