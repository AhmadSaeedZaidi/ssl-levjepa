# Literature & Research Design Notes

This document tracks the external research literature that informed key architectural, experimental, and diagnostic pivots in `ssl-levjepa`, mapping each concept directly to the repository's modules, issues, and empirical findings.

---

## 1. Joint-Embedding Predictive Architectures (JEPA) & Latent World-Model Planning

| Work / Concept | Core Idea Used | How It Shaped `ssl-levjepa` |
|---|---|---|
| **LeVJEPA** (MLO-lab, pinned in `upstream/LeVJEPA`) & **Meta V-JEPA** (Bardes et al., 2024) | Self-supervised masked latent prediction avoiding pixel reconstruction. | Motivated the initial deterministic RGB simulator study (`dataset.py`, `training.py`, `probes.py`, `ablations.py`). Frozen RGB probes underperformed simple RGB centroid/CNN baselines (`1.20` vs `0.41 m/s`), motivating the pivot to structured entity state. |
| **V-JEPA 2 / V-JEPA 2-AC** (Assran et al., Meta FAIR, 2025) | Two-stage recipe: action-free latent pretraining followed by an action-conditioned latent predictor for zero-shot / low-data planning. | Motivated the two-stage `ActionFreeJEPA` (Stage 1, `train_entity.py`) $\to$ `CandidateValueJEPA` (Stage 2, `train_support.py`) architecture in `ac_ejepa.py` (Issues #4, #6, #7, #9). |
| **ActWorld-JEPA** (2026) & **TD-MPC2** (Hansen et al., 2024) | Candidate-conditioned latent reranking inside a shared encoder forward pass; decoder-free implicit world model for real-time MPC. | Motivated `predict_encoded()` shared-context caching and batched $K$-candidate ONNX scoring (`NativeOnnxScorer.java`, `DeadlineSupportPolicy.java`), achieving `2.15 ms p99` full-path live latency with `0%` deadline fallbacks (PR #8). |
| **Value-Guided Action Planning with JEPA** (Destrade et al., 2025/2026) & **TD-JEPA** (ICLR 2026) | Pure latent prediction does not guarantee a tactically useful value landscape; shaping latent geometry with value / auxiliary predictive targets improves downstream planning. | Motivated adding `--aux-kinematic-weight` in Stage 1 (PR #6, #8, #10), which improved 1s ball RMSE to `0.912–0.913 m` (beating the `0.927 m` supervised kinematic baseline) and lane RMSE to `0.0250–0.0253 m`. |
| **VICReg** (Bardes et al., 2022) | Explicit variance floor + off-diagonal covariance penalty to prevent representation collapse without contrastive negative pairs. | Implemented via `variance_covariance` / `masked_variance_covariance` in `ac_ejepa.py` and tracked via `min_dim_std` and `effective_rank` (`train_entity.py`); raising `--reg-weight 0.10` with 60 epochs lifted `min_dim_std` from `0.65` to `0.87–0.91` (PR #10). |
| **Action-Ignoring / Null-Action Pathology & GT-Zero Gap** (2025–2026 AC-JEPA / latent world-model analyses) | Predictors trained with absolute latent MSE on frozen passive encoders often minimize loss by predicting shared background dynamics while ignoring small action interventions. | Directly diagnosed the PR #10 Stage-2 bottleneck (`0.47–0.51` validation concordance despite passing Stage 1). Motivated Issue #11: running the GT-Zero Gap diagnostic, adding **Counterfactual Latent Difference Loss** ($\mathcal{L}_{\text{cf-diff}}$ subtracting $a_0$), and testing low-LR encoder unfreezing. |
| **JEPA-TTT** (2026) | Persistent self-supervised test-time training of the action-conditioned predictor using live transitions to handle dynamics / opponent shift. | Planned for Phase 4 cross-opponent generalization against RoboTeam Twente and The A-Team (`docs/JEPA_Beat_Sumatra_Master_Plan.md`). |

---

## 2. Multi-Agent Soccer Tactics, Game Theory & RoboCup SSL

| Work / Concept | Core Idea Used | How It Shaped `ssl-levjepa` |
|---|---|---|
| **CMDragons: Coerce & Attack** (Mendoza et al., CMU) | Two-stage opponent-driven planning: move an off-ball support robot to pull/coerce a defender, then let the passer exploit the newly opened lane. | Motivated the pivot from low-leverage 2-receiver pass selection (`+0.79 pp`, only 47 alternate kicks in 2,400 starts) to off-ball support runs (`SupportPolicy.java`, `SupportTrial.java`), where even a fixed `cut_behind` rule showed `+2.9 pp` headroom with fewer turnovers. |
| **TacticAI** (Wang et al., Google DeepMind / Liverpool FC, 2024) | Geometric deep learning over player graphs with exact pitch reflection symmetry ($D_2$) and counterfactual evaluation of tactical setups. | Motivated longitudinal $y \mapsto -y$ pitch mirror augmentation (`mirror_batch` in `entity_data.py`), set/graph entity attention with pairwise distance bias (`DistanceSetLayer`), and paired counterfactual layout rollouts (`support_corpus.py`). |
| **GameFormer** (Huang et al., 2023) | Hierarchical Stackelberg (leader-follower) attention where agent plans condition opponent responses before evaluating resulting board evolution. | Motivated the two-stage interaction block in `CandidateValueJEPA` (`to_opponents` $\to$ `to_board` in `ac_ejepa.py`). |
| **EDMS & Pitch-Control Soccer MARL** (2025–2026) | Enriching raw player coordinates with explicit relational tactical features (marking clearance, passing-lane clearance, open goal angle, pitch control) + legal action masking to reduce value variance on small datasets. | Motivated variable legal action masking (`min_legal=2`, lifting corpus retention from `27.8%` to `94.4%` in PR #8) and adding 4 target-waypoint pitch-control / lane-clearance features to candidate descriptors in Issue #11. |
| **TIGERs Mannheim Sumatra & Hybrid RoboCup SSL RL** (2023–2026 league literature) | Classical STP planners (Sumatra) remain strong at low-level control, safety, and legality; ML gains come from augmenting specific tactical sub-decisions while preserving classical execution and strict `<5 ms` deadlines. | Defines the repository's core hybrid design: Sumatra handles candidate legality, collision avoidance, motion, and kicks; AC-EJEPA scores legal tactical choices under a hard `5 ms` Java/ONNX deadline (`DeadlineSupportPolicy.java`). |

---

## 3. Chronology of Literature-Driven Pivots

1. **Nov 2026 (`096d41c`):** Visual LeVJEPA RGB probes $\to$ structured-state forecasting + 2-receiver pass selection (established clean Sumatra causality & audit infrastructure, but receiver selection had low ceiling).
2. **Nov 29 – Dec 1, 2026 (Issues #1–#6, PRs #4–#6):** Pivoted to Action-Conditioned Entity-JEPA on CMDragons-style off-ball support runs, compact `width=96` architecture, Java-embedded ONNX (`<2.2 ms p99`), and `min_legal=2` action masking (`94.4%` retention).
3. **Dec 1, 2026 (Issue #9, PR #10):** 60-epoch compact Stage-1 + auxiliary kinematic shaping cleared Gate 1 on all 3 seeds, beating the supervised kinematic baseline on ball and lane RMSE; first 400-layout live pilot revealed Stage-2 `~0.50` validation concordance.
4. **Dec 1, 2026 (Issue #11):** Diagnosed Stage-2 concordance bottleneck via AC-JEPA *Action-Ignoring Pathology* and *EDMS / Pitch-Control* literature $\to$ offline-first GT-Zero diagnostic, $\mathcal{L}_{\text{cf-diff}}$ counterfactual difference loss, tactical waypoint features, and low-LR unfreezing before scaling live runs.
