"""Score frozen receiver heads at recorded AI commitment timestamps."""
import math
import time

import numpy as np
from scipy.special import softmax

from .coordination import (MS, SEEDS, align_labels, checkpoint_encoder, encode_candidates, locate_candidates,
                           rgb_image, state_features, state_snapshot)
from .coordination_sim import episodes_from_trace
from .experiment import write_json
from .receiver_probe import add_visual


def decision_windows(output, use_state_anchor):
    from .dataset import encoded

    for path in sorted((output/"simulator").rglob("native_*.jsonl.gz")):
        for rows,trace in episodes_from_trace(path):
            assignment = next((r for r in trace["trial"] if r["event"]=="assignment"),None)
            if assignment is None:
                continue
            dt = assignment["timestamp_ns"] - 10*MS
            sampled = [rows[math.floor(i*100/30+.5)] for i in range(len(rows))
                       if math.floor(i*100/30+.5)<len(rows)]
            history = [r for r in sampled if r["timestamp_ns"]<=dt][-16:]
            info = dict(source=str(path.relative_to(output)),episode=trace["episode_id"],assignment=assignment)
            if len(history)!=16:
                yield info,"short_history",None,None,None,None
                continue
            images = np.stack([rgb_image(encoded(r)) for r in history])
            info["last_observed_ns"] = history[-1]["timestamp_ns"]
            info["first_observed_ns"] = history[0]["timestamp_ns"]
            sender = assignment["team"],assignment["sender"]
            state = [state_snapshot(r) for r in history]
            anchor = None
            if use_state_anchor:
                position = next(r[2:4] for r in state[-1]["robots"] if tuple(r[:2])==sender)
                point = np.asarray(position)*[1,-1]*(232/state[-1]["field_length"])+128
                anchor = (sender[0],point)
            tracked, reason = locate_candidates(images[-3:],sender_track=anchor)
            match = align_labels(tracked,state[-1]) if tracked is not None else None
            if tracked is not None and (match is None or match[0]!=sender):
                reason = "rgb_sender_or_pose_mismatch"
            if reason:
                candidates = sorted(tuple(bot[:2]) for bot in state[-1]["robots"]
                                    if bot[0]==sender[0] and tuple(bot[:2])!=sender)
                yield info,reason,None,None,state_features(state,sender,candidates),candidates
                continue
            yield (info,None,images,np.vstack((tracked[1],tracked[2])),
                   state_features(state,*match),match[1])


def ranked(output, arm, design, candidates, feasible):
    with np.load(output/f"ranker_{arm}.npz") as data:
        logits = ((design-data["center"])/data["scale"])@data["w"]
    ids = [i for i,(_,idx) in enumerate(candidates) if idx in feasible]
    assert {candidates[i][1] for i in ids} == set(feasible)
    probs = softmax(logits[ids])
    return {"receiver":candidates[ids[probs.argmax()]][1],
            "probabilities":{candidates[i][1]:float(p) for i,p in zip(ids,probs,strict=True)}}


def score_shadow(baseline, output, use_state_anchor=False):
    import torch

    torch.set_num_threads(4)
    payload = list(decision_windows(output,use_state_anchor))
    good = [item for item in payload if item[1] is None]
    for info,reason,_,_,state,candidates in payload:
        info["rgb_exclusion"] = reason
        info["heads"] = {}
        if state is not None:
            info["heads"]["state"] = ranked(output,"state",state,candidates,info["assignment"]["candidates"])
    elapsed = {}
    if good:
        video = torch.from_numpy(np.stack([item[2] for item in good]))
        xy = np.stack([item[3] for item in good])
        for seed in SEEDS:
            stage = baseline/"seeds"/str(seed)/"training"
            for kind in ("random","pretrained"):
                tag = f"state_{kind}_{seed}"
                model,_ = checkpoint_encoder(stage,kind)
                started = time.perf_counter()
                image = add_visual(encode_candidates(model,video,xy))
                elapsed[tag] = time.perf_counter()-started
                for (info,_,_,_,state,candidates),vision in zip(good,image,strict=True):
                    design = np.concatenate((state,vision),axis=1)
                    info["heads"][tag] = ranked(output,tag,design,candidates,info["assignment"]["candidates"])
    result = {"assignments":len(payload),"state_scored":sum(bool(item[0]["heads"]) for item in payload),
              "vision_scored":len(good),"frozen_encoding_wall_sec":elapsed,"use_state_anchor":use_state_anchor,
              "records":[item[0] for item in payload]}
    filename = "shadow_state_anchor.json" if use_state_anchor else "shadow.json"
    write_json(output/"simulator"/filename,result)
    return result
