# RoboCup SSL tactical learning

This repository studies learned tactical decisions in RoboCup Small Size League. The current system uses **structured robot and ball state** to score two feasible pass receivers proposed by TIGERs Mannheim's Sumatra. Sumatra handles candidate generation, legality checks, movement, and kicks.

## Current results

The latest headless Sumatra experiment ran **2,400 held-out layouts and 14,400 rollouts** across six policies in 60 simulator sessions. The pretrained state scorer chose 64 alternate receivers, 47 reached a verified kick, and 46 completed. Its team produced 275 shots after a completed pass, compared with 255 and 257 for the two native controls.

The difference versus the mean of the native controls was **+0.79 percentage points per scheduled start** with a 95% session-bootstrap interval of **−0.40 to +1.96**. Accepted pretrained decisions had **3.58 ms p95** latency. The advantage over native Sumatra remains uncertain. The 4.3-second controlled starts used native Sumatra on both sides, and 261 of 275 measured shots in the pretrained arm came from one scenario family. [Machine-readable results](docs/results/tactical-2026-11-29.json)

## Start here

| I want to… | Read |
|---|---|
| Trace a receiver decision through the simulator | [Java receiver hook](simulation/sumatra/java/ReceiverTrial.java) · [Python scorer](src/ssl_levjepa/tactical_policy.py) |
| Review the live comparison and statistics | [Experiment runner](src/ssl_levjepa/tactical_overnight.py) · [Independent audit](src/ssl_levjepa/tactical_live_audit.py) |
| Review data collection and the state encoder | [State corpus](src/ssl_levjepa/state_collection.py) · [State pretraining](src/ssl_levjepa/state_pretraining.py) |
| Review the next-generation AC-EJEPA planner & counterfactual pipeline | [AC-EJEPA model](src/ssl_levjepa/ac_ejepa.py) · [Counterfactual data & audit](src/ssl_levjepa/counterfactual_data.py) · [Training CLI](src/ssl_levjepa/ac_ejepa_train.py) · [Master plan](docs/JEPA_Beat_Sumatra_Master_Plan.md) |
| Review the earlier vision experiments | [Vision dataset](src/ssl_levjepa/dataset.py) · [Vision ablations](src/ssl_levjepa/ablations.py) · [Pinned upstream LeVJEPA](https://github.com/MLO-lab/LeVJEPA/tree/a748e0fbaa0ec548cad283978b818779708a3bd7) |

## Quick start

The documented full environment uses Linux or WSL2, Python 3.12, Git, curl, and a Java 21 JDK. Simulation and tactical scoring run on CPU. The locked environment includes CUDA-enabled PyTorch for the state-pretraining and historical vision workflows.

```bash
git clone --recurse-submodules https://github.com/AhmadSaeedZaidi/ssl-levjepa.git
cd ssl-levjepa
bash bootstrap.sh
source .venv/bin/activate
ssl-levjepa simulator setup
ssl-levjepa coordination tactical-coverage \
  --output outputs/review_coverage --first-block 70000 --blocks 24
```

That command runs paired native and receiver-intervention trials and writes a local audit. For the full tactical workflow, use `python -m ssl_levjepa.state_collection --help`, `python -m ssl_levjepa.state_pretraining --help`, `python -m ssl_levjepa.tactical_benchmark --help`, and `python -m ssl_levjepa.tactical_overnight --help` in that order. Datasets, checkpoints, and raw logs are stored in Git-ignored `outputs/`.

## Relationship to LeVJEPA

The project began with deterministic RGB rendering from Sumatra and frozen LeVJEPA probes for ball motion and localization. The original workflow is preserved here and the upstream model is pinned in the [LeVJEPA submodule](upstream/LeVJEPA). The current tactical scorer runs on structured state and uses a separate masked entity forecaster.
