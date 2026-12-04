"""Collect session-separated outcomes for all six plays from each recorded native warm-up."""
from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from .conservative_replay import CHECKS, kinematics
from .experiment import checksum, write_json
from .play_data import CONSERVATIVE_REWARD_WEIGHTS, source_episodes, transitions
from .play_learning import PLAYS, PlayValue, load_stage1, pooled_play_state
from .play_rollout import REPLAY_SLATE_SIZE, capture_with_retry
from .train_entity import SEEDS
from .train_play import GAMMA


LAYOUTS_PER_SESSION = 4
SECONDS = 12
SPLITS = ("train", "train", "train", "train", "validation", "test")
RIDGE = .1
RETURN_TIE = .01
SUPPLEMENT_WEIGHT = .25
REPEAT_THRESHOLDS = {"discounted_return": RETURN_TIE, "same_possession_xg": .001,
                     "shots": 0, "goals": 0, "turnovers": 0}


def schedule(cohort="pilot"):
    first_layout, splits = {
        "pilot": (710_000, SPLITS),
        "coverage": (720_000, ("train",) * 18 + ("validation",) * 6 + ("test",) * 6),
    }[cohort]
    for division, size, base in (("DIV_B", 6, first_layout), ("DIV_A", 11, first_layout + 1000)):
        for session, split in enumerate(splits):
            yield division, size, base + session * LAYOUTS_PER_SESSION, split


def summarize_slate(episodes, layout):
    if (len(episodes) != REPLAY_SLATE_SIZE or any(row["layout_seed"] != layout
            or row["branch_slot"] != slot or row["warmup_replayed"] != (slot > 0)
            for slot, row in enumerate(episodes))):
        raise ValueError(f"Incomplete branch group for layout {layout}")
    anchor, *replays = episodes
    if anchor["fixed_play"] != 0 or {row["fixed_play"] for row in replays} != set(range(len(PLAYS))):
        raise ValueError(f"Missing fixed play for layout {layout}")
    anchor_history = [kinematics(frame) for frame in anchor["frames"][:16]]
    anchor_reset = kinematics(anchor["initial_state"])
    outcomes = {}
    inputs = None
    for row in episodes:
        phase = row["decisions"]
        if (row["duration_s"] != SECONDS or len(phase) != 2 * SECONDS
                or any(tick["play"] != 0 for tick in phase[4:])):
            raise ValueError(f"Native return was mistimed on layout {layout}")
        pre = row["pre_decision"]
        history = [kinematics(frame) for frame in row["frames"][:16]]
        play = row["fixed_play"]
        intended = phase[0]["legal_alternatives"] and phase[0]["play"] == play
        record, metrics = transitions(row, reward_weights=CONSERVATIVE_REWARD_WEIGHTS)
        if row is anchor:
            inputs = {key: record[key][0] for key in ("history", "valid", "legal")}
        name = PLAYS[play] if row is not anchor else "native_anchor"
        outcomes[name] = {
            "episode_id": row["episode_id"], "branch_slot": row["branch_slot"],
            "exact_reset": anchor_reset == kinematics(row["initial_state"]),
            "exact_history": len(history) == 16 and history == anchor_history,
            "same_decision_state": all(pre[team][key] == anchor["pre_decision"][team][key]
                                       for team in ("blue", "yellow") for key in CHECKS),
            "intended_first_play": intended, "intervention_ticks": int((record["action"] != 0).sum()),
            "discounted_return": float((record["reward"] * GAMMA ** np.arange(len(phase))).sum()),
            **{key: metrics[key] for key in ("shots", "goals", "turnovers", "same_possession_xg", "possession_share")},
        }
    return {"layout_seed": layout, "outcomes": outcomes}, inputs


def collect(output, classes, java, controller, port, workers, repeat_training=False, cohort="pilot"):
    if repeat_training and cohort != "pilot":
        raise ValueError("Repeated training captures are registered only for the pilot cohort")
    output.mkdir(parents=True, exist_ok=True)
    build_hash, controller_hash = checksum(classes.parent / "build.json"), checksum(controller)

    def run(job):
        index, (division, size, base, split) = job
        folder = output / f"{division}_{split}_{base}"
        first_episode = 730_000 if cohort == "coverage" else 714_000 if repeat_training else 712_000
        first = first_episode + index * 100
        episodes = LAYOUTS_PER_SESSION * REPLAY_SLATE_SIZE
        capture_with_retry(folder, classes, java, controller, port=port + index * 10, division=division,
                           roster=[size, size], first=first, layout_first=base, episodes=episodes,
                           seconds=SECONDS, play=0, cpu_threads=1, replay_slate=True)
        protocol_path = folder / "protocol.json"
        protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
        expected = {"division": division, "roster": [size, size], "first_layout_seed": base, "first_episode": first,
                    "episodes": episodes, "duration_s": SECONDS, "replay_slate": True,
                    "build_sha256": build_hash, "controller_sha256": controller_hash}
        if any(protocol.get(key) != value for key, value in expected.items()):
            raise ValueError(f"Invalid slate capture provenance at {folder}")
        records = list(source_episodes(folder))
        if [row["episode_id"] for row in records] != list(range(first, first + episodes)):
            raise ValueError(f"Unexpected episodes at {folder}")
        rows, inputs = [], []
        for layout in range(LAYOUTS_PER_SESSION):
            offset = layout * REPLAY_SLATE_SIZE
            outcome, context = summarize_slate(records[offset:offset + REPLAY_SLATE_SIZE], base + layout)
            rows.append(outcome)
            inputs.append(context)
        temp = folder / "selector_inputs.partial"
        features = folder / "selector_inputs.npz"
        with temp.open("wb") as stream:
            np.savez_compressed(stream, layout_seed=np.arange(base, base + LAYOUTS_PER_SESSION),
                                **{key: np.stack([row[key] for row in inputs]) for key in inputs[0]})
        temp.replace(features)
        print(f"Verified {folder.name}", flush=True)
        return {"capture": folder.name, "division": division, "split": split, "layouts": rows,
                "trace_sha256": checksum(folder / "episodes.jsonl"), "protocol_sha256": checksum(protocol_path),
                "selector_inputs_sha256": checksum(features)}

    jobs = (job for job in schedule(cohort) if not repeat_training or job[-1] == "train")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        sessions = list(pool.map(run, enumerate(jobs)))
    write_json(output / "manifest.json", {
        "schema": "play-replay-slates-v1", "duration_s": SECONDS, "return_discount": GAMMA,
        "build_sha256": build_hash, "controller_sha256": controller_hash, "sessions": sessions,
        "repeated_training": repeat_training, "cohort": cohort,
    })


def read_qualified_slates(root, *, splits=None):
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (manifest["schema"] != "play-replay-slates-v1" or manifest["duration_s"] != SECONDS
            or manifest["return_discount"] != GAMMA):
        raise ValueError("Unknown full-slate dataset schema")
    qualified, seen = [], set()
    cohort = manifest.get("cohort", "pilot")
    jobs = (job for job in schedule(cohort) if not manifest.get("repeated_training") or job[-1] == "train")
    for (division, _, base, split), entry in zip(jobs, manifest["sessions"], strict=True):
        if entry["split"] != split or entry["division"] != division:
            raise ValueError("Full-slate dataset split changed")
        if splits is not None and split not in splits:
            continue
        capture = root / entry["capture"]
        if cohort == "coverage":
            if entry["capture"] != f"{division}_{split}_{base}":
                raise ValueError("Unexpected capture for the registered coverage session")
            runtime = json.loads((capture / "runtime.json").read_text(encoding="utf-8"))
            if (runtime["status"] != "completed"
                    or runtime["source_sha256"] != entry["trace_sha256"]
                    or checksum(capture / "episodes.jsonl") != entry["trace_sha256"]
                    or checksum(capture / "protocol.json") != entry["protocol_sha256"]):
                raise ValueError(f"Coverage capture provenance changed at {capture}")
        source = capture / "selector_inputs.npz"
        if checksum(source) != entry["selector_inputs_sha256"]:
            raise ValueError("Full-slate feature shard changed")
        with np.load(source, allow_pickle=False) as shard:
            layouts = list(range(base, base + LAYOUTS_PER_SESSION))
            if ([row["layout_seed"] for row in entry["layouts"]] != layouts
                    or shard["layout_seed"].tolist() != layouts or seen.intersection(layouts)):
                raise ValueError("Repeated or unexpected layouts in the full-slate dataset")
            seen.update(layouts)
            for index, item in enumerate(entry["layouts"]):
                outcomes = item["outcomes"]
                if set(outcomes) != {"native_anchor", *PLAYS}:
                    raise ValueError("Outcome records do not contain the registered play slate")
                if not all(row["exact_reset"] and row["exact_history"] and row["same_decision_state"]
                           and row["intended_first_play"] for row in outcomes.values()):
                    continue
                native = outcomes["native_auto"]["discounted_return"]
                anchor = outcomes["native_anchor"]["discounted_return"]
                target = [outcomes[play]["discounted_return"] - (native + anchor) / 2 for play in PLAYS[1:]]
                qualified.append({"layout_seed": layouts[index], "division": division, "split": split,
                                  "session": entry["capture"],
                                  "native_repeat_delta": native - anchor, "target": target,
                                  **{key: shard[key][index] for key in ("history", "valid", "legal")},
                                  "intervention_ticks": [outcomes[play]["intervention_ticks"] for play in PLAYS[1:]]})
    return qualified


def ridge_predictions(features, target, train, supplement=None, observed=None):
    def standardize(values):
        center = values[train].mean(axis=0)
        scale = values[train].std(axis=0).clip(min=1e-3)
        return ((values - center) / scale).clip(-6, 6) / np.sqrt(values.shape[1])

    features = standardize(features)
    if supplement is not None:
        features = np.concatenate((features, np.sqrt(SUPPLEMENT_WEIGHT) * standardize(supplement)), axis=1)
    if observed is not None:
        scores = []
        for column, mask in enumerate((observed & train[:, None]).T):
            if not mask.any():
                raise ValueError("Every alternative play needs at least one observed outcome")
            basis = features[mask]
            labels = target[mask, column]
            mean = labels.mean()
            dual = np.linalg.solve(basis @ basis.T + RIDGE * np.eye(len(basis)), labels - mean)
            scores.append((features @ basis.T) @ dual + mean)
        return np.column_stack(scores)
    labels = target[train]
    mean = labels.mean(axis=0)
    basis = features[train]
    dual = np.linalg.solve(basis @ basis.T + RIDGE * np.eye(len(basis)), labels - mean)
    return (features @ basis.T) @ dual + mean


def probe_metrics(predicted, target):
    predicted = np.pad(predicted, ((0, 0), (1, 0)))
    target = np.pad(target, ((0, 0), (1, 0)))
    left, right = np.triu_indices(len(PLAYS), k=1)
    truth = target[:, left] - target[:, right]
    forecast = predicted[:, left] - predicted[:, right]
    informative = np.abs(truth) > RETURN_TIE
    signs = np.sign(forecast[informative])
    eligible = informative.sum()
    realized_regret = target.max(axis=1) - target[np.arange(len(target)), predicted.argmax(axis=1)]
    return {"layouts": len(target), "informative_pairs": int(eligible),
            "rmse": float(np.sqrt(np.square(predicted[:, 1:] - target[:, 1:]).mean())),
            "observed_argmax_regret": float(realized_regret.mean()),
            "direction_agreement": (float(np.where(signs == 0, .5, signs == np.sign(truth[informative])).mean())
                                    if eligible else None)}


@torch.inference_mode()
def probe(data, stage1, output):
    torch.set_num_threads(2)
    rows = read_qualified_slates(data)
    masks = {split: np.asarray([row["split"] == split for row in rows]) for split in set(SPLITS)}
    if any(mask.sum() < 2 for mask in masks.values()):
        raise ValueError("Too few qualified layouts in at least one split")
    train = masks["train"]
    target = np.asarray([row["target"] for row in rows], dtype=float)
    history = torch.from_numpy(np.stack([row["history"] for row in rows]))
    valid = torch.from_numpy(np.stack([row["valid"] for row in rows]))
    models = {}

    def record(name, predictions, initialize=None):
        models[name] = {"stage1_sha256": initialize,
                        "predictions": predictions.tolist(),
                        "metrics": {split: probe_metrics(predictions[mask], target[mask])
                                    for split, mask in sorted(masks.items())}}

    record("play_mean", np.broadcast_to(target[train].mean(axis=0), target.shape))
    raw = pooled_play_state(history.float(), valid).numpy().astype(float)
    record("raw_state", ridge_predictions(raw, target, train))
    gate = json.loads((stage1 / "gate_17a.json").read_text(encoding="utf-8"))
    if not gate["pass"]:
        raise ValueError("The full-slate probe requires the qualified expanded Stage-1 initializers")
    for seed in SEEDS:
        checkpoint = stage1 / f"seed_{seed}" / f"epoch_{gate['epochs']:03}.pt"
        digest = checksum(checkpoint)
        if digest != gate["seeds"][str(seed)]["checkpoint_sha256"]:
            raise ValueError("Stage-1 initializer changed after qualification")
        torch.manual_seed(seed)
        encoder = PlayValue().backbone.eval()
        random = encoder(history.float(), valid)[1].numpy().astype(float)
        record(f"random_encoder_{seed}", ridge_predictions(random, target, train))
        load_stage1(encoder, checkpoint, seed)
        pretrained = encoder(history.float(), valid)[1].numpy().astype(float)
        record(f"pretrained_{seed}", ridge_predictions(pretrained, target, train), digest)
    write_json(output, {"manifest_sha256": checksum(data / "manifest.json"), "ridge": RIDGE,
                        "return_tie": RETURN_TIE, "qualified": [
                            {key: row[key] for key in ("layout_seed", "division", "split", "native_repeat_delta", "target")}
                            for row in rows], "models": models})


def coverage_masks(train, actions, seed):
    """Keep the training states fixed while thinning their available interventions."""
    indices = np.flatnonzero(train)
    rng = np.random.default_rng(seed)
    selected = np.tile(rng.permutation(actions), (len(indices) + actions - 1) // actions)[:len(indices)]
    rng.shuffle(selected)
    sparse = np.zeros((len(train), actions), dtype=bool)
    sparse[indices, selected] = True
    broad = np.broadcast_to(train[:, None], sparse.shape)
    return {"single_uniform": sparse, "full_slate": broad}


def selected_return(predictions, target):
    scores = np.pad(predictions, ((0, 0), (1, 0)))
    outcomes = np.pad(target, ((0, 0), (1, 0)))
    return outcomes[np.arange(len(scores)), scores.argmax(axis=1)]


def coverage_interval(delta, rows, mask):
    """Resample whole capture sessions within each arena on the same paired layouts."""
    rng = np.random.default_rng(17)
    total = np.zeros(2000)
    count = np.zeros(2000)
    for division in ("DIV_A", "DIV_B"):
        groups = defaultdict(list)
        for row, value, keep in zip(rows, delta, mask):
            if keep and row["division"] == division:
                groups[row["session"]].append(value)
        selected = rng.integers(len(groups), size=(len(total), len(groups)))
        total += np.asarray([sum(values) for values in groups.values()])[selected].sum(axis=1)
        count += np.asarray([len(values) for values in groups.values()])[selected].sum(axis=1)
    return {"mean": float(delta[mask].mean()), "session_bootstrap_95": np.quantile(total / count, [.025, .975]).tolist()}


def audit_coverage_inputs(rows):
    inputs = {}
    counts = defaultdict(lambda: {"layouts": 0, "sessions": set(), "intervention_ticks": [0] * (len(PLAYS) - 1)})
    for row in rows:
        digest = sha256()
        for key in ("history", "valid", "legal"):
            digest.update(row[key].tobytes())
        before = inputs.setdefault(digest.hexdigest(), row["split"])
        if before != row["split"]:
            raise ValueError("An exact selector input appears in multiple coverage splits")
        key = f"{row['split']}/{row['division']}"
        entry = counts[key]
        entry["layouts"] += 1
        entry["sessions"].add(row["session"])
        entry["intervention_ticks"] = [a + b for a, b in zip(entry["intervention_ticks"], row["intervention_ticks"], strict=True)]
    return {"unique_selector_inputs": len(inputs), "strata": {
        key: {**entry, "sessions": len(entry["sessions"])} for key, entry in sorted(counts.items())}}


@torch.inference_mode()
def coverage_probe(data, stage1, output):
    """Measure label coverage with fixed starts, frozen features, and downstream capacity."""
    torch.set_num_threads(2)
    manifest = data / "manifest.json"
    if json.loads(manifest.read_text(encoding="utf-8")).get("cohort") != "coverage":
        raise ValueError("The coverage probe requires the independently collected coverage cohort")
    rows = read_qualified_slates(data)
    audit = audit_coverage_inputs(rows)
    masks = {split: np.asarray([row["split"] == split for row in rows]) for split in sorted(set(SPLITS))}
    for split, mask in masks.items():
        for division in ("DIV_A", "DIV_B"):
            sessions = {row["session"] for row, keep in zip(rows, mask) if keep and row["division"] == division}
            if len(sessions) < 4:
                raise ValueError(f"Too few qualified {division} {split} sessions")
    train = masks["train"]
    target = np.asarray([row["target"] for row in rows], dtype=float)
    history = torch.from_numpy(np.stack([row["history"] for row in rows])).float()
    valid = torch.from_numpy(np.stack([row["valid"] for row in rows]))
    raw = pooled_play_state(history, valid).numpy().astype(float)
    gate = json.loads((stage1 / "gate_17a.json").read_text(encoding="utf-8"))
    if not gate["pass"]:
        raise ValueError("The coverage probe requires qualified Stage-1 initializers")
    runs = {}
    for seed in SEEDS:
        checkpoint = stage1 / f"seed_{seed}" / f"epoch_{gate['epochs']:03}.pt"
        digest = checksum(checkpoint)
        if digest != gate["seeds"][str(seed)]["checkpoint_sha256"]:
            raise ValueError("Stage-1 initializer changed after qualification")
        torch.manual_seed(seed)
        encoder = PlayValue().backbone.eval()
        random = encoder(history, valid)[1].numpy().astype(float)
        load_stage1(encoder, checkpoint, seed)
        pretrained = encoder(history, valid)[1].numpy().astype(float)
        runs[str(seed)] = {"stage1_sha256": digest, "coverage": {}}
        returns = {}
        for name, observed in coverage_masks(train, target.shape[1], seed).items():
            predictions = {"native": np.zeros_like(target)}
            mean = np.where(observed, target, 0.).sum(axis=0) / observed.sum(axis=0)
            predictions["play_mean"] = np.broadcast_to(mean, target.shape)
            for model, features in (("raw_state", raw), ("random_encoder", random), ("pretrained", pretrained)):
                predictions[model] = ridge_predictions(features, target, train, observed=observed)
            returns[name] = {model: selected_return(values, target) for model, values in predictions.items()}
            runs[str(seed)]["coverage"][name] = {
                "observed_layouts_by_play": observed.sum(axis=0).tolist(),
                "models": {model: {"metrics": {split: probe_metrics(values[mask], target[mask])
                                              for split, mask in masks.items()},
                                  "predictions": values.tolist()} for model, values in predictions.items()},
            }
        broad, sparse = returns["full_slate"], returns["single_uniform"]
        contrasts = {f"full_minus_single_{model}": broad[model] - sparse[model] for model in broad}
        contrasts.update({f"full_pretrained_minus_{model}": broad["pretrained"] - broad[model]
                          for model in ("native", "play_mean", "raw_state", "random_encoder")})
        runs[str(seed)]["paired_selected_return"] = {
            comparison: {split: coverage_interval(delta, rows, masks[split]) for split in ("validation", "test")}
            for comparison, delta in contrasts.items()
        }
    write_json(output, {"manifest_sha256": checksum(manifest), "input_audit": audit, "ridge": RIDGE, "runs": runs,
                        "plays": list(PLAYS[1:]), "layouts": [
                            {key: row[key] for key in ("layout_seed", "division", "split", "session", "target",
                                                      "native_repeat_delta")} for row in rows]})


@torch.inference_mode()
def supplement_probe(data, stage1, output):
    """Leave whole training sessions out when testing an additive frozen feature kernel."""
    torch.set_num_threads(2)
    rows = read_qualified_slates(data, splits={"train"})
    history = torch.from_numpy(np.stack([row["history"] for row in rows])).float()
    valid = torch.from_numpy(np.stack([row["valid"] for row in rows]))
    labels = np.asarray([row["target"] for row in rows], dtype=float)
    sessions = np.asarray([row["session"] for row in rows])
    groups = sorted(set(sessions))
    raw = pooled_play_state(history, valid).numpy().astype(float)
    results = {}

    def evaluate(name, supplement=None, digest=None):
        oof = np.empty_like(labels)
        for session in groups:
            held = sessions == session
            oof[held] = ridge_predictions(raw, labels, ~held, supplement)[held]
        results[name] = {"metrics": probe_metrics(oof, labels),
                         "by_session": {session: probe_metrics(oof[sessions == session], labels[sessions == session])
                                        for session in groups},
                         "predictions": oof.tolist(), "stage1_sha256": digest}

    evaluate("raw_state")
    gate = json.loads((stage1 / "gate_17a.json").read_text(encoding="utf-8"))
    if not gate["pass"]:
        raise ValueError("The frozen feature supplement needs qualified expanded Stage-1 checkpoints")
    for seed in SEEDS:
        checkpoint = stage1 / f"seed_{seed}" / f"epoch_{gate['epochs']:03}.pt"
        digest = checksum(checkpoint)
        if digest != gate["seeds"][str(seed)]["checkpoint_sha256"]:
            raise ValueError("Stage-1 initializer changed after qualification")
        torch.manual_seed(seed)
        encoder = PlayValue().backbone.eval()
        evaluate(f"raw_plus_random_{seed}", encoder(history, valid)[1].numpy().astype(float))
        load_stage1(encoder, checkpoint, seed)
        evaluate(f"raw_plus_pretrained_{seed}", encoder(history, valid)[1].numpy().astype(float), digest)
    write_json(output, {"manifest_sha256": checksum(data / "manifest.json"), "ridge": RIDGE,
                        "supplement_weight": SUPPLEMENT_WEIGHT, "return_tie": RETURN_TIE,
                        "layouts": [row["layout_seed"] for row in rows], "training_sessions": groups,
                        "models": results})


def anchor_records(root, session):
    folder = root / session["capture"]
    if checksum(folder / "episodes.jsonl") != session["trace_sha256"]:
        raise ValueError(f"Changed source trace at {folder}")
    return {row["layout_seed"]: row for row in source_episodes(folder) if row["branch_slot"] == 0}


def slate_parity(left, right, a, b):
    within_checks = ("exact_reset", "exact_history", "same_decision_state", "intended_first_play")
    within = all(all(value[key] for key in within_checks) for slate in (left, right) for value in slate.values())
    a_frames, b_frames = a["frames"][:16], b["frames"][:16]
    return {
        "within_both": within,
        "exact_reset": kinematics(a["initial_state"]) == kinematics(b["initial_state"]),
        "exact_history": len(a_frames) == len(b_frames) == 16
        and all(kinematics(x) == kinematics(y) for x, y in zip(a_frames, b_frames, strict=True)),
        "same_decision_state": a["pre_decision"] == b["pre_decision"],
    }


def outcome_rank_credit(first, second, threshold):
    """Score repeat agreement on unordered play pairs, with half credit for an asymmetric tie."""
    left, right = np.triu_indices(len(PLAYS), k=1)
    values = np.asarray([first, second])
    differences = values[:, left] - values[:, right]
    a, b = np.where(np.abs(differences) > threshold, np.sign(differences), 0)
    both_tie = (a == 0) & (b == 0)
    half = (a == 0) ^ (b == 0)
    credit = ((a == b) & ~both_tie).sum() + .5 * half.sum()
    return float(credit), int((~both_tie).sum())


def summarize_repeatability(by_arena):
    rng = np.random.default_rng(171232)
    summary = {}
    for field in REPEAT_THRESHOLDS:
        observed = np.zeros(2)
        bootstrap = np.zeros((8_000, 2))
        for sessions in by_arena.values():
            values = np.asarray([session[field] for session in sessions])
            observed += values.sum(axis=0)
            bootstrap += values[rng.integers(len(values), size=(len(bootstrap), len(values)))].sum(axis=1)
        nonempty = bootstrap[:, 1] > 0
        interval = np.quantile(bootstrap[nonempty, 0] / bootstrap[nonempty, 1], [.025, .975]) if nonempty.any() else None
        summary[field] = {"informative_pairs": int(observed[1]),
                          "agreement": float(observed[0] / observed[1]) if observed[1] else None,
                          "ci95": interval.tolist() if interval is not None else None}
    return summary


def measure_repeatability(data, repeat, output):
    paths = [root / "manifest.json" for root in (data, repeat)]
    first, second = (json.loads(path.read_text(encoding="utf-8")) for path in paths)
    if (first.get("repeated_training") or not second.get("repeated_training")
            or any(first[key] != second[key] for key in ("schema", "duration_s", "return_discount",
                                                         "build_sha256", "controller_sha256"))):
        raise ValueError("Slate repetitions need the original overlay and registered training protocol")
    originals = [session for session in first["sessions"] if session["split"] == "train"]
    by_arena = defaultdict(list)
    rows = []
    jobs = (job for job in schedule() if job[-1] == "train")
    for (division, _, base, _), a_session, b_session in zip(jobs, originals, second["sessions"], strict=True):
        name = f"{division}_train_{base}"
        if any(session["capture"] != name or session["division"] != division or session["split"] != "train"
               for session in (a_session, b_session)):
            raise ValueError("The repeated slate schedule must contain training sessions only")
        anchors = anchor_records(data, a_session), anchor_records(repeat, b_session)
        tally = {field: np.zeros(2) for field in REPEAT_THRESHOLDS}
        for offset, (a, b) in enumerate(zip(a_session["layouts"], b_session["layouts"], strict=True)):
            seed = base + offset
            if a["layout_seed"] != seed or b["layout_seed"] != seed:
                raise ValueError("A repeat changed the registered layout")
            left, right = a["outcomes"], b["outcomes"]
            checks = slate_parity(left, right, anchors[0][seed], anchors[1][seed])
            values = {field: [[slate[play][field] for play in PLAYS] for slate in (left, right)]
                      for field in REPEAT_THRESHOLDS}
            if all(checks.values()):
                for field, pair in values.items():
                    tally[field] += outcome_rank_credit(*pair, REPEAT_THRESHOLDS[field])
            rows.append({"layout_seed": seed, "division": division, "session": name,
                         "parity": checks, "values": values})
        by_arena[division].append(tally)
    write_json(output, {"manifest_sha256": [checksum(path) for path in paths], "thresholds": REPEAT_THRESHOLDS,
                        "layouts": rows, "outcomes": summarize_repeatability(by_arena)})


def pack_advantages(data, repeat, audit, output):
    """Pack native-relative advantages using matched repeats from training sessions."""
    digests = [checksum(root / "manifest.json") for root in (data, repeat)]
    evidence = json.loads(audit.read_text(encoding="utf-8"))
    if evidence["manifest_sha256"] != digests:
        raise ValueError("The repeated-state audit refers to different slate captures")
    matched = [row["layout_seed"] for row in evidence["layouts"] if all(row["parity"].values())]
    first, second = ({row["layout_seed"]: row for row in read_qualified_slates(root, splits={"train"})}
                     for root in (data, repeat))
    if not matched or len(set(matched)) != len(matched) or not set(matched) <= first.keys() & second.keys():
        raise ValueError("Paired supervision needs unique, qualified training layouts")
    rows = [first[seed] for seed in matched]
    if any(not np.array_equal(first[seed][key], second[seed][key])
           for seed in matched for key in ("history", "valid", "legal")):
        raise ValueError("Matched rollout features changed across repeats")
    advantages = (np.asarray([row["target"] for row in rows]) +
                  np.asarray([second[seed]["target"] for seed in matched])) * .5
    output.mkdir(parents=True, exist_ok=False)
    path = output / "advantages.npz"
    np.savez_compressed(path, layout_seed=np.asarray(matched), advantages=advantages.astype(np.float32),
                        **{key: np.stack([row[key] for row in rows]) for key in ("history", "valid", "legal")})
    write_json(output / "manifest.json", {
        "schema": "paired-play-advantages-v1", "split": "train", "layout_seeds": matched,
        "source_manifest_sha256": digests, "repeatability_sha256": checksum(audit), "sha256": checksum(path),
    })


def main():
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    collector = commands.add_parser("collect")
    for name in ("output", "classes", "java", "controller"):
        collector.add_argument(f"--{name}", type=Path, required=True)
    collector.add_argument("--port", type=int, default=25_500)
    collector.add_argument("--workers", type=int, default=3)
    collector.add_argument("--cohort", choices=("pilot", "coverage"), default="pilot")
    collector.add_argument("--repeat-training", action="store_true",
                           help="Run the registered training layouts again in fresh processes with new episode IDs")
    for name in ("probe", "supplement-probe", "coverage-probe"):
        probes = commands.add_parser(name)
        for arg in ("data", "stage1", "output"):
            probes.add_argument(f"--{arg}", type=Path, required=True)
    repeated = commands.add_parser("measure-repeatability")
    for arg in ("data", "repeat", "output"):
        repeated.add_argument(f"--{arg}", type=Path, required=True)
    advantages = commands.add_parser("pack-advantages")
    for arg in ("data", "repeat", "audit", "output"):
        advantages.add_argument(f"--{arg}", type=Path, required=True)
    args = vars(parser.parse_args())
    command = args.pop("command")
    {"collect": collect, "probe": probe, "supplement-probe": supplement_probe, "coverage-probe": coverage_probe,
     "measure-repeatability": measure_repeatability, "pack-advantages": pack_advantages}[command](**args)


if __name__ == "__main__":
    main()
