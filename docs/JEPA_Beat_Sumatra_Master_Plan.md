# Master Plan: Beating Sumatra with Action-Conditioned Entity-JEPA

**Target repository:** `ssl-levjepa` (RoboCup Small Size League)  
**Primary compute:** Local RTX 3060 12GB (`bf16` + `torch.compile`) + Local multi-core CPU (Sumatra JVM shards)  
**Reserve compute:** Kaggle 2× Tesla T4 (up to 45h/week for large sweeps, 5-seed paper runs, or large-scale SSL log pretraining)  
**Primary objective:** Achieve a statistically significant, reproducible, multi-seed live tactical victory over native **Sumatra** (and generalize to external SSL opponents) using a **JEPA world model** operating within a strict `<5 ms` real-time inference budget.

---

## 1. Diagnosis: Why the Current Pipeline Has Not Yet Beaten Sumatra

Based on the completed live evaluation (`2,400 layouts × 6 policies = 14,400 rollouts`) and offline studies:

1. **JEPA is not being used as a world model for planning yet.**  
   The current system trains a *passive, action-free* kinematic forecaster (predicting raw ball/robot XY at 100–1,000 ms), freezes its entity embeddings, and fits a linear regularized logistic head to choose between two pre-filtered receivers. That is a 1-step contextual bandit on observational features—not latent world-model planning.
2. **Low-leverage decision point.**  
   Sumatra's classical planner is already near-optimal at static 2-receiver pass filtering. Across 2,400 layouts, the hook qualified ~411–442 times, changed Sumatra's decision 64 times, and actually kicked to the alternate receiver **47 times**.
3. **Observational confounding & kinematic-only pretraining loss.**  
   A passive forecaster trained on native Sumatra play learns *what Sumatra usually does*, not *how defenders react counterfactually when you take a different action*. Uniform XY RMSE weights an irrelevant back-field robot equally to a 10 cm defender shift blocking a shooting lane.
4. **Pre-decision eligibility variance & scenario concentration.**  
   In the live table, `Eligible` starts varied from `411` (Random) and `413/420` (Native) to `435` (Pretrained), while `261/275` (`~95%`) of pretrained shots came from one `legacy` scenario family.
5. **Inference latency tail.**  
   `25 / 435` (`5.7%`) of eligible starts fell back to native Sumatra due to the `5 ms` Java-to-Python scoring deadline (`3.58 ms p95`).

---

## 2. Implemented Core Modules

* `src/ssl_levjepa/ac_ejepa.py`:
  * `EntityJEPAEncoder` + frozen EMA `target_encoder` (`d_model=192`, causal temporal conv + 3-layer distance-biased Pre-LN Transformer)
  * Exact $D_2$ pitch mirror symmetry (`mirror_state`, `mirror_action`, and `score_candidates(..., mirror_average=True)`)
  * `StackelbergPredictor` (Stage A: action $\to$ opponent cross-attention; Stage B: full board evolution; multi-horizon $\Delta \in \{250, 500, 1000\}$ ms)
  * `TacticalValueHead`, `RawStateScorer` control, `jepa_latent_loss`, `vicreg_regularization`, `pairwise_counterfactual_ranking_loss`, `latent_health_metrics`, `select_support_action`, and `export_scorer_onnx`
* `src/ssl_levjepa/counterfactual_data.py`:
  * Compressed `float16` paired counterfactual shard writer/reader + SHA-256 `manifest.json`
  * Strict `verify_counterfactual_corpus` auditor (NaN/Inf, `<10 ms` causality guard, `state_hash_match >= 98%`, family shot dominance `<= 35%`, disjoint split `layout_id`s)
  * `CounterfactualDataset` with on-the-fly $y \mapsto -y$ pitch mirror augmentation + `cmdragons_heuristic_policy` non-learned baseline
* `src/ssl_levjepa/ac_ejepa_train.py`:
  * Stage-1 + Stage-2 training CLI with `smoke` mode, `bf16`, `torch.compile`, multi-seed support, and matched controls (`pretrained`, `random_encoder`, `raw_state`)
* `src/ssl_levjepa/tactical_live_audit.py`:
  * Upgraded with `conditional_eligible_delta` to separate post-decision policy skill from pre-decision eligibility drift.

---

## 3. Phased Execution Plan (RTX 3060 12GB Primary + Kaggle Reserve)

| Phase | Goal | Local CPU Work | RTX 3060 12GB GPU Work | Quantitative Go / No-Go Gate |
|---|---|---|---|---|
| **Phase 0: Fix Measurement & Latency** | Clean testbed before learning | Build `SupportTrial.java`, balanced `TacticalStarts` v2, ONNX Runtime in Java (or persistent batched server), verify `<1e-4` state-hash parity | None | `state_hash_match >= 98%`; balanced shot distribution across 4 families; dummy ONNX model `<2.0 ms p99` with `0%` deadline fallbacks. |
| **Phase 1: Stage-1 Action-Free Entity-JEPA** | Strong multi-agent dynamics representation | Package existing 12k passive episodes + public SSL match logs into unified `float16` shards (~200k windows) | Train AC-EJEPA encoder + EMA target encoder (3 seeds: `11, 29, 47`, `bf16`, `torch.compile`, mirror aug, ~30–45 min/seed) | Non-collapsed latents (`min_dim_std > 0.8`, high effective rank); 1s decoded ball RMSE $\le 0.85\text{ m}$; linear probe beats prior kinematic-RMSE encoder across all 3 seeds. |
| **Phase 2: Counterfactual Support Runs + Stage-2 Post-Training** | First true Action-Conditioned JEPA planner | Generate **6,000–10,000 layouts × $K=5$ counterfactuals** locally + `--verify` | Post-train Stackelberg $P_\phi + V_\psi$ with joint JEPA + value + pairwise ranking loss across 3 seeds × all controls (~2–3h total) | Offline pairwise win-rate & top-1 expected shot gain beats Native Sumatra AND Random Encoder across all 3 seeds; live eval shows positive gain with non-inferior turnovers. |
| **Phase 3: Closed-Loop DAgger + Sequential Control** | Compound gains to decisively beat Sumatra | Collect **5,000–8,000 Round-2 on-policy counterfactuals** (failure cases + 500 ms re-arming) | Unfreeze Stage-1 encoder at low LR (`1e-5`), retrain with hard-negative weighting (~2–3h total), export ONNX | **Primary Milestone:** On locked fresh `2,400+` paired layouts, AC-EJEPA achieves `95% session-bootstrap CI > 0` vs. mean Native Sumatra across all 3 seeds, `<0.5%` fallbacks. |
| **Phase 4: External Opponents & JEPA-TTT** | Generalize beyond Sumatra-vs-Sumatra | Stand up **RoboTeam Twente** & **The A-Team** on shared simulator/referee (color-swapped) | Train lightweight LoRA predictor adapter + online self-supervised **JEPA-TTT** (~2h total) | Positive tactical gain vs. both Sumatra and an unseen external opponent. |
