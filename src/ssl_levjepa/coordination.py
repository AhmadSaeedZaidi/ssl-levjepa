"""Prepare kick-aligned receiver examples and extract frozen RGB features."""
import bisect
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import io
import itertools
import json
import math
import time

import numpy as np

from .experiment import checksum, write_json
from .layout import enable_upstream

SPLITS = ("train", "validation")
SEEDS = (42, 43, 44)
MS = 1_000_000
TEAMS = ("BLUE", "YELLOW")


def identity(bot):
    return bot["team"], bot["id"]


def distances(row):
    ball = row["ball"]["position_m"][:2]
    return sorted((math.dist(bot["pose_m_rad"][:2], ball), identity(bot), bot) for bot in row["robots"])


def reception(rows, start, end, sender, kicks, min_ticks=3):
    previous = None
    streak = clear = 0
    released = False
    for row in rows[start+1:end+1]:
        x, y, _ = row["ball"]["position_m"]
        length, width = row["field_size_m"]
        tick = row["timestamp_ns"]
        if abs(x) > length/2 or abs(y) > width/2:
            return "out", None, tick
        contacts = [identity(bot) for bot in row["robots"] if bot["ball_contact"]]
        clear = clear + 1 if sender not in contacts else 0
        released |= clear >= 2
        contact = contacts[0] if len(contacts) == 1 else None
        streak = streak + 1 if contact is not None and contact == previous else int(contact is not None)
        previous = contact
        if contact is not None and streak >= min_ticks:
            if contact != sender:
                return "teammate" if contact[0] == sender[0] else "opponent", contact, tick
            if released:
                return "sender_recovery", contact, tick
        if tick in kicks:
            return "another_kick", None, tick
    return "timeout", None, rows[end]["timestamp_ns"]


def observed_window(rendered, kick):
    timestamps = [row["timestamp_ns"] for row in rendered]
    end = bisect.bisect_right(timestamps, kick - 100*MS)
    return rendered[end-16:end] if end >= 16 else []


def state_snapshot(row):
    return {
        "robots": [[*identity(b), *b["pose_m_rad"][:2], *b["velocity_mps_radps"][:2]] for b in row["robots"]],
        "ball": row["ball"]["position_m"]+row["ball"]["velocity_mps"],
        "field_length": row["field_size_m"][0],
    }


def episodes(dataset, split, sessions):
    from .dataset import _recorded_rows

    for session in sessions:
        name = f"v2_session_{session:03d}"
        source = dataset / "trajectories" / f"{name}.jsonl.gz"
        for episode, group in itertools.groupby(_recorded_rows(source), key=lambda row: row["episode_id"]):
            yield name, episode, list(group)


def scan_session(task):
    dataset, split, session, row_offset = task
    counts = Counter()
    events, state = [], []
    for j, (name, episode, rows) in enumerate(episodes(dataset, split, [session])):
        assert episode == session*1_000_000 + j
        start_row = row_offset + j*128
        times = {row["timestamp_ns"]: i for i,row in enumerate(rows)}
        kicks = {row["last_kick_timestamp_ns"] for row in rows} - {None}
        rendered = [row for row in rows if row["sample_idx"] >= 0]
        assert len(rendered) == 128 and all(b-a == 10*MS for a,b in zip(times,list(times)[1:]))
        for stamp in sorted(kicks):
            if stamp < rows[0]["timestamp_ns"]:
                counts["placement"] += 1
                continue
            i = times.get(stamp)
            if i is None or rows[i]["last_kick_timestamp_ns"] != stamp:
                counts["unaligned"] += 1
                continue
            visible = observed_window(rendered, stamp)
            if not visible:
                counts["short_history"] += 1
                continue
            if i+100 >= len(rows):
                counts["short_followup"] += 1
                continue
            armed = [(key, bot) for d,key,bot in distances(rows[i]) if d <= .18
                     and not bot["action_applied_last_10ms"]["disarm"]
                     and bot["action_applied_last_10ms"]["kick_speed_mps"] > 0]
            if len(armed) != 1:
                counts["ambiguous_event_sender"] += 1
                continue
            sender, actor = armed[0]
            past = distances(visible[-1])
            if past[0][1] != sender or past[0][0] > .30 or past[1][0]-past[0][0] < .05:
                counts["unresolved_observation_sender"] += 1
                continue
            label, receiver, terminal = reception(rows,i,i+100,sender,kicks)
            sensitivity = reception(rows,i,i+100,sender,kicks,min_ticks=1)[0] if split == "train" else None
            candidates = sorted(identity(b) for b in visible[-1]["robots"]
                                if identity(b) != sender and b["team"] == sender[0])
            events.append({
                "event": f"{episode}:{stamp}", "episode": episode, "session": name, "split": split,
                "scenario": rows[i]["scenario_family"], "kick_ns": stamp,
                "observation_ns": [row["timestamp_ns"] for row in visible],
                "start_row": start_row+visible[0]["sample_idx"], "sample_idx": visible[0]["sample_idx"],
                "sender": sender, "outcome": label, "one_tick_outcome": sensitivity,
                "receiver": receiver, "terminal_ns": terminal, "candidates": candidates,
                "kick_command_mps": actor["action_applied_last_10ms"]["kick_speed_mps"]/1000,
            })
            state.append([state_snapshot(r) for r in visible])
            counts[label] += 1
    return events, state, dict(counts)


def rgb_image(blob):
    from PIL import Image
    return np.asarray(Image.open(io.BytesIO(blob)).convert("RGB"))


def color_centers(rgb):
    from scipy.ndimage import find_objects, label
    r,g,b = np.moveaxis(rgb.astype(np.float32), -1, 0)
    masks = {
        "BLUE": (b>129) & (b>1.45*g) & (b>1.8*r),
        "YELLOW": (g>135) & (r>156) & (b<.56*g) & (r<1.4*g),
        "ball": (r>170) & (g>45) & (g<180) & (b<100) & (r>1.3*g),
    }
    centers = {}
    for name, mask in masks.items():
        groups, _ = label(mask, structure=np.ones((3,3)))
        hits = []
        for idx, bounds in enumerate(find_objects(groups),1):
            y,x = np.nonzero(groups[bounds] == idx)
            if len(x) >= 2:
                hits.append([x.mean()+bounds[1].start+.5,y.mean()+bounds[0].start+.5])
        centers[name] = np.array(sorted(hits), dtype=np.float32).reshape(-1,2)
    return centers


def match_points(left, right, radius):
    from scipy.optimize import linear_sum_assignment
    cost = np.linalg.norm(left[:,None]-right[None],axis=-1)
    a,b = linear_sum_assignment(cost)
    return {int(i):int(j) for i,j in zip(a,b) if cost[i,j] <= radius}


def locate_candidates(frames, sender_track=None):
    """Find candidates in causal RGB, with an optional observed passer position."""
    observations = [color_centers(img) for img in frames]
    final = observations[-1]
    if sender_track is None:
        if len(final["ball"]) != 1:
            return None, "ball_detection"
        bots = sorted((float(np.linalg.norm(pos - final["ball"][0])),team,i)
                      for team in TEAMS for i,pos in enumerate(final[team]))
        if not bots or bots[0][0] > 9:
            return None, "rgb_sender"
        _,team,j = bots[0]
    else:
        team, point = sender_track
        match = match_points(np.asarray([point]),final[team],3)
        if not match:
            return None,"tracked_sender_detection"
        j = match[0]
    positions = final[team]
    if len(positions) != 6:
        return None, "candidate_count"
    support = Counter(i for recent in observations[:-1] for i in match_points(positions,recent[team],7))
    if any(not support[i] for i in range(len(positions))):
        return None, "track_support"
    return (team,positions[j],np.delete(positions,j,axis=0)), None


def align_labels(tracked, state):
    """Match labels to RGB detections using simulator state at the cutoff."""
    team, sender, possible = tracked
    teammates = [row for row in state["robots"] if row[0] == team]
    px = np.array([row[2:4] for row in teammates]) * [1,-1] * (232/state["field_length"]) + 128
    mapping = match_points(np.vstack((sender,possible)),px,3)
    if len(mapping) != 6:
        return None
    keys = [tuple(teammates[mapping[i]][:2]) for i in range(6)]
    return keys[0], keys[1:]


def state_features(history, sender, candidates):
    snapshots = []
    for snapshot in (history[0],history[7],history[-1]):
        robots = {(team,idx):np.array(values) for team,idx,*values in snapshot["robots"]}
        src = robots[sender]
        ball = np.array(snapshot["ball"])[[0,1,3,4]]
        opponents = np.stack([v for key,v in robots.items() if key[0] != sender[0]])
        destinations = []
        for key in candidates:
            dst = robots[key]
            rel = dst-src
            length = np.linalg.norm(rel[:2])
            alpha = ((opponents[:,:2]-src[:2]) @ rel[:2])/max(length**2,.001)
            closest = src[:2]+np.clip(alpha[:,None],0,1)*rel[:2]
            lane = np.sort(np.linalg.norm(opponents[:,:2]-closest,axis=1))[:2]
            nearest = np.sort(np.linalg.norm(opponents[:,:2]-dst[:2],axis=1))[:2]
            destinations.append(np.r_[src,ball-src,dst,rel,length,lane,nearest])
        snapshots.append(destinations)
    return np.concatenate(snapshots,axis=1).astype(np.float32)


def prepare(dataset, output):
    protocol = json.loads((dataset/"protocol.json").read_text())
    tasks = []
    for split in SPLITS:
        for i,session in enumerate(protocol["split_sessions"][split]):
            tasks.append((dataset,split,session,i*20*128))
    with ProcessPoolExecutor(max_workers=4) as pool:
        scans = list(pool.map(scan_session,tasks))
    import lance
    stores = {split:lance.dataset(str(dataset/split/"train.lance")) for split in SPLITS}
    counts = {split:Counter() for split in SPLITS}
    ledger, features, positions = [], [], []
    for (_, split, _, _), (events, histories, excluded) in zip(tasks,scans,strict=True):
        counts[split].update(excluded)
        for event, history in zip(events,histories,strict=True):
            indices = list(range(event["start_row"]+13,event["start_row"]+16))
            rows = stores[split].take(indices, columns=["frame","episode_idx","timestamp_ns","step_idx"]).to_pylist()
            assert [row["timestamp_ns"] for row in rows] == event["observation_ns"][-3:]
            assert all(row["episode_idx"] == event["episode"] for row in rows)
            tracked, reason = locate_candidates([rgb_image(row["frame"]) for row in rows])
            if tracked is not None:
                matched = align_labels(tracked,history[-1])
                if matched is None:
                    reason = "pose_correspondence"
                elif matched[0] != event["sender"]:
                    reason = "sender_correspondence"
                else:
                    event["candidate_order"] = matched[1]
                    event["feature_index"] = len(features)
                    features.append(state_features(history,*matched))
                    positions.append(np.vstack((tracked[1],tracked[2])))
            event["tracking_exclusion"] = reason
            if reason:
                counts[split][reason] += 1
            ledger.append(event)
    write_json(output/"exclusions.json",counts)
    with (output/"events.jsonl").open("w",encoding="utf-8") as stream:
        for event in ledger:
            stream.write(json.dumps(event)+"\n")
    np.savez_compressed(output/"observations.npz", state=np.stack(features), xy=np.stack(positions))
    for split in SPLITS:
        print(split,Counter((event["outcome"],event["tracking_exclusion"] is None)
                            for event in ledger if event["split"] == split),flush=True)
    return ledger


def events_from(output):
    return [json.loads(line) for line in (output/"events.jsonl").read_text().splitlines()]


def review_examples(dataset, output):
    """Write a fixed training-only review sample from native physics ticks."""
    from PIL import Image, ImageDraw
    from .dataset import render

    groups = defaultdict(list)
    for event in events_from(output):
        if event["split"] == "train":
            groups[event["outcome"],event["sender"][0]].append(event)
    rng = np.random.default_rng(20261118)
    examples = [groups[key][rng.integers(len(groups[key]))] for key in sorted(groups)]
    sessions = sorted({int(e["session"].split("_")[-1]) for e in examples})
    wanted = {e["episode"] for e in examples}
    records = {episode:rows for _,episode,rows in episodes(dataset,"train",sessions) if episode in wanted}
    destination = output/"review"
    destination.mkdir(exist_ok=True)
    ledger = []
    sheets = defaultdict(list)
    for e in examples:
        rows = records[e["episode"]]
        by_time = {r["timestamp_ns"]:r for r in rows}
        end = e["observation_ns"][-1]
        window = observed_window([r for r in rows if r["sample_idx"]>=0],e["kick_ns"])
        # Removing the future, including any future RGB steps, leaves the input rows intact.
        prefix = [r for r in rows if r["timestamp_ns"]<=end and r["sample_idx"]>=0]
        assert [r["timestamp_ns"] for r in window] == e["observation_ns"]
        assert observed_window(prefix,e["kick_ns"]) == window
        label = {k:e[k] for k in ("event","outcome","sender","receiver","scenario","kick_ns","terminal_ns")}
        label["contact_evidence"] = [{"offset_ms":(stamp-e["kick_ns"])//MS,
                                     "bots":[identity(b) for b in by_time[stamp]["robots"] if b["ball_contact"]]}
                                    for stamp in sorted(by_time)
                                    if e["terminal_ns"]-30*MS <= stamp <= e["terminal_ns"]]
        ledger.append(label)
        panels = [render(by_time[t]) for t in (end,e["kick_ns"],e["terminal_ns"])]
        row = Image.new("RGB",(768,283),(16,22,24))
        draw = ImageDraw.Draw(row)
        for i,(name,panel) in enumerate(zip(("Observed cutoff","Kick","Outcome"),panels,strict=True)):
            row.paste(panel,(256*i,22))
            draw.text((256*i+8,5),name,fill="white")
        draw.text((8,270),f'{e["event"]}   {e["scenario"]}   {e["sender"]} to {e["receiver"]}   {e["outcome"]}',fill="white")
        sheets[e["outcome"]].append(row)
    for label,panels in sheets.items():
        canvas = Image.new("RGB",(768,283*len(panels)))
        for i,panel in enumerate(panels):
            canvas.paste(panel,(0,i*283))
        canvas.save(destination/f"{label}.png")
    write_json(destination/"timeline.json",ledger)
    return ledger


def checkpoint_encoder(stage, arm):
    import torch
    from omegaconf import OmegaConf
    enable_upstream()
    from model import Encoder

    config = OmegaConf.load(stage/"config.yaml")
    model = Encoder(**config.model)
    checkpoint = stage/("initial_encoder.pt" if arm=="random" else "checkpoints/final.ckpt")
    weights = torch.load(checkpoint,map_location="cpu",weights_only=arm=="random")
    if arm != "random":
        weights = {k.removeprefix("encoder."):v for k,v in weights["state_dict"].items() if k.startswith("encoder.")}
    model.load_state_dict(weights,strict=True)
    return model.cuda().eval().requires_grad_(False), checkpoint


def encode_candidates(model, video, xy):
    import torch
    import torch.nn.functional as F

    mean = torch.tensor([.485,.456,.406],device="cuda").view(1,1,3,1,1)
    std = torch.tensor([.229,.224,.225],device="cuda").view(1,1,3,1,1)
    pixels = video.cuda().permute(0,1,4,2,3).float()/255
    images = F.interpolate(pixels.flatten(0,1),size=(224,224),mode="bilinear",
                           align_corners=False,antialias=True).reshape(-1,16,3,224,224)
    with torch.inference_mode():
        with torch.autocast("cuda",dtype=torch.bfloat16):
            readout,grid,_ = model((images-mean)/std)
        # Sample the last causal grid at RGB-only detections.
        query = torch.tensor(xy/128-1,device="cuda").unsqueeze(2)
        local = F.grid_sample(grid[:,-1].float().transpose(1,2).reshape(-1,192,14,14),
                              query,padding_mode="border",align_corners=False).squeeze(-1).transpose(1,2)
        scene = torch.cat((local[:,0],readout.float()),dim=1)
        feature = torch.cat((local[:,1:],scene[:,None].expand(-1,5,-1)),dim=2)
        assert torch.isfinite(feature).all()
    return feature.cpu().numpy()


def extract(dataset, baseline, output):
    import torch
    enable_upstream()
    from data import WindowedLanceDataset

    torch.set_num_threads(4)
    events = [e for e in events_from(output) if e["tracking_exclusion"] is None and e["outcome"] != "another_kick"]
    positions = np.load(output/"observations.npz")["xy"]
    stores = {s:WindowedLanceDataset([str(dataset/s/"train.lance")],[0],256,256) for s in SPLITS}
    metrics = {}
    for seed in SEEDS:
        stage = baseline/"seeds"/str(seed)/"training"
        for arm in ("random","pretrained"):
            key = f"{arm}_{seed}"
            path = output/f"{key}.npz"
            if path.exists():
                with np.load(path) as stored:
                    assert stored["events"].tolist() == [e["event"] for e in events]
                    telemetry = json.loads(stored["telemetry"].item())
                    assert checksum(telemetry["checkpoint"]) == telemetry["checkpoint_sha256"]
                    metrics[key] = telemetry
                continue
            model, checkpoint = checkpoint_encoder(stage,arm)
            torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()
            blocks, keys = [], []
            with torch.inference_mode():
                for split in SPLITS:
                    subset = [e for e in events if e["split"] == split]
                    for i in range(0,len(subset),32):
                        batch = subset[i:i+32]
                        rows = np.stack([np.arange(e["start_row"],e["start_row"]+16) for e in batch])
                        video = stores[split].__getitems__(rows)["clip"]
                        xy = positions[[e["feature_index"] for e in batch]]
                        blocks.append(encode_candidates(model,video,xy))
                        keys.extend(e["event"] for e in batch)
            wall = time.perf_counter()-started
            metrics[key] = {"wall_sec":wall,"clips":len(keys),"peak_reserved_bytes":torch.cuda.max_memory_reserved(),
                            "checkpoint":str(checkpoint),"checkpoint_sha256":checksum(checkpoint)}
            temp = output/f".{key}.npz"
            np.savez_compressed(temp,events=keys,features=np.concatenate(blocks),telemetry=json.dumps(metrics[key]))
            temp.replace(path)
            print(key,metrics[key],flush=True)
    return metrics
