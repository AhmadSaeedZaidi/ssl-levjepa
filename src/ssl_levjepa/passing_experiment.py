"""Run balanced native and frozen-policy passing trials in Sumatra."""
from collections import Counter
import json
import math
import os
import random
from socketserver import StreamRequestHandler, TCPServer
import subprocess
import threading
import time

import numpy as np

from .coordination import (MS, SEEDS, align_labels, checkpoint_encoder, encode_candidates,
                           locate_candidates, rgb_image, state_features, state_snapshot)
from .coordination_sim import compile_overlay, episodes_from_trace
from .experiment import checksum, write_json
from .layout import resolve_path
from .simulator import SUMATRA_RUNTIME

ARMS = ("NATIVE","STATE","RANDOM","PRETRAINED")
SUCCESS = {"controlled_reception","one_touch"}


def schedule(first_block, blocks, native_repeat):
    rng = random.Random(2026111809)
    values = []
    for block in range(first_block,first_block+blocks):
        # Within each lane and side, cycle all checkpoint seeds.
        seed = SEEDS[(block//6)%len(SEEDS)]
        arms = ["NATIVE","NATIVE"] if native_repeat else list(ARMS)
        rng.shuffle(arms)
        values.extend({"block":block,"arm":arm,"encoder_seed":seed} for arm in arms)
    return values


class FrozenPolicies:
    def __init__(self, baseline, pilot):
        import torch

        self.torch = torch
        torch.set_num_threads(4)
        self.ranking = {}
        self.models = {}
        for tag in ["state",*(f"state_{kind}_{seed}" for seed in SEEDS for kind in ("random","pretrained"))]:
            with np.load(pilot/f"ranker_{tag}.npz") as data:
                self.ranking[tag] = tuple(data[key].copy() for key in ("center","scale","w"))
        for seed in SEEDS:
            stage = baseline/"seeds"/str(seed)/"training"
            for kind in ("random","pretrained"):
                self.models[kind,seed],_ = checkpoint_encoder(stage,kind)
        # Warm each model with the same shape used by the live batch.
        empty = torch.zeros((1,16,256,256,3),dtype=torch.uint8)
        xy = np.broadcast_to(np.array([128,128],dtype=np.float32),(1,6,2)).copy()
        for model in self.models.values():
            encode_candidates(model,empty,xy)

    def choose(self, request):
        from .dataset import encoded
        from .receiver_probe import add_visual

        timestamp = request["timestamp_ns"]
        rows = request["history"]
        actual = [r["timestamp_ns"] for r in rows]
        if len(rows)!=16 or actual[-1]>timestamp-10*MS or not {b-a for a,b in zip(actual,actual[1:])}<={30*MS,40*MS}:
            raise ValueError("Invalid pre-decision history")
        team, actor = request["team"], request["sender"]
        sender = team,actor
        data = [state_snapshot(r) for r in rows]
        candidates = sorted(tuple(r[:2]) for r in data[-1]["robots"] if r[0]==team and r[1]!=actor)
        mode = request["mode"]
        state = state_features(data,sender,candidates)
        tag, design, status = "state", state, "state"
        if mode != "STATE":
            anchor = next(r[2:4] for r in data[-1]["robots"] if tuple(r[:2])==sender)
            px = np.array(anchor)*[1,-1]*(232/data[-1]["field_length"])+128
            images = np.stack([rgb_image(encoded(r)) for r in rows])
            tracked,reason = locate_candidates(images[-3:],sender_track=(team,px))
            matched = align_labels(tracked,data[-1]) if tracked else None
            if matched is None or matched[0]!=sender:
                status = "state_fallback_"+(reason or "pose_matching")
            else:
                candidates = matched[1]
                state = state_features(data,*matched)
                frames = self.torch.from_numpy(images[None])
                xy = np.vstack((tracked[1],tracked[2]))[None]
                key = mode.lower(),request["seed"]
                raw = encode_candidates(self.models[key],frames,xy)
                design = np.concatenate((state,add_visual(raw)[0]),axis=1)
                tag = f"state_{key[0]}_{key[1]}"
                status = "vision"
        legal = {i for i,(_,slot) in enumerate(candidates) if slot in request["candidates"]}
        if {candidates[i][1] for i in legal} != set(request["candidates"]):
            raise ValueError("Live legal receiver has no track")
        center, scale, weight = self.ranking[tag]
        logits = ((design-center)/scale)@weight
        # Break ties deterministically with the existing candidate order.
        winner = max(sorted(legal),key=lambda i:logits[i])
        return {"receiver":candidates[winner][1],"status":status,"last_observed_ns":actual[-1],
                "candidate_logits":{candidates[i][1]:float(logits[i]) for i in sorted(legal)}}


def serve(policies, log):
    class Handler(StreamRequestHandler):
        def handle(self):
            request = json.loads(self.rfile.readline(2_000_000))
            started = time.perf_counter()
            try:
                response = policies.choose(request)
            except (ValueError,KeyError,StopIteration) as error:
                response = {"receiver":-1,"status":type(error).__name__,"detail":str(error)}
            try:
                self.wfile.write((json.dumps(response)+"\n").encode("utf-8"))
            except (BrokenPipeError, ConnectionResetError):
                response["client_disconnected"] = True
            data = {k:v for k,v in request.items() if k!="history"}
            data.update(response=response,wall_ms=(time.perf_counter()-started)*1000)
            log.write(json.dumps(data)+"\n")
            log.flush()

    server = TCPServer(("127.0.0.1",0),Handler)
    worker = threading.Thread(target=server.serve_forever,daemon=True)
    worker.start()
    return server,worker


def warm_policy(policies, trace_path):
    """Prime rendering and scoring with a native development decision."""
    for rows, trace in episodes_from_trace(trace_path):
        assignment = next((r for r in trace["trial"] if r["event"]=="assignment"),None)
        if assignment is None:
            continue
        cutoff = assignment["timestamp_ns"]-10*MS
        samples = [rows[math.floor(i*100/30+.5)] for i in range(len(rows))
                   if math.floor(i*100/30+.5)<len(rows)]
        past = [r for r in samples if r["timestamp_ns"]<=cutoff][-16:]
        if len(past)!=16:
            continue
        request = {**assignment,"history":past}
        checks = {}
        for mode, seed in [("STATE",42),*((mode,seed) for seed in SEEDS for mode in ("RANDOM","PRETRAINED"))]:
            started = time.perf_counter()
            response = policies.choose({**request,"mode":mode,"seed":seed})
            checks[f"{mode}_{seed}"] = {"wall_ms":1000*(time.perf_counter()-started),"status":response["status"]}
        return checks
    raise ValueError(f"No causal decision available for policy warm-up in {trace_path}")


def run(output, baseline, pilot, lombok, first_block, blocks, native_repeat=False, ticks=530,
        *, planned=None, policy_factory=None, warmup_trace=None):
    output, baseline, pilot = map(resolve_path,(output,baseline,pilot))
    if blocks<1 or ticks<255:
        raise ValueError("Passing trials require at least one block and a full decision/follow-up window")
    output.mkdir(parents=True,exist_ok=False)
    planned = schedule(first_block,blocks,native_repeat) if planned is None else planned
    write_json(output/"schedule.json",planned)
    write_json(output/"protocol.json",{
        "first_block":first_block,"blocks":blocks,"native_repeat":native_repeat,"ticks":ticks,
        "minimum_native_commitment_ms":50,"latest_assignment_ms":(ticks-200)*10,
        "observation_frames":16,"observation_guard_ms":10,"outcome_window_ms":2000,
        "control_contacts":3,"baseline":str(baseline),"heads":str(pilot),
        "head_sha256":{p.name:checksum(p) for p in sorted(pilot.glob("ranker_state*.npz"))},
        "arms":list(ARMS) if not native_repeat else ["NATIVE","NATIVE"],
    })
    simulate_schedule(output,planned,lombok,ticks,
                      None if native_repeat else (policy_factory or (lambda:FrozenPolicies(baseline,pilot))),
                      warmup_trace or pilot/"simulator"/"native_0.jsonl.gz")
    return analyze(output)


def simulate_schedule(output, planned, lombok, ticks, policy_factory=None, warmup_trace=None):
    """Execute a frozen schedule and keep the exact native rollout archive."""
    if not (output/"schedule.json").exists():
        write_json(output/"schedule.json",planned)
    classes = compile_overlay(output,resolve_path(lombok) if lombok else None)
    classpath = os.pathsep.join([str(classes),str(SUMATRA_RUNTIME/"lib"/"*")])
    record = output/"rollouts.jsonl.gz"
    started = time.perf_counter()
    with (output/"sumatra.log").open("x",encoding="utf-8") as sim_log, \
            (output/"scores.jsonl").open("x",encoding="utf-8") as policy_log:
        server = worker = None
        try:
            if policy_factory:
                policies = policy_factory()
                if warmup_trace and warmup_trace.is_file():
                    write_json(output/"warmup.json",warm_policy(policies,warmup_trace))
                server,worker = serve(policies,policy_log)
                if hasattr(policies, "warm_server"):
                    policies.warm_server(server.server_address)
            port = server.server_address[1] if server else 0
            command = ["java","-Xmx3g","-cp",classpath,"CoordinationSmoke",str(record),"SCHEDULE",
                       str(output/"schedule.json"),str(port),str(ticks)]
            subprocess.run(command,cwd=SUMATRA_RUNTIME,stdout=sim_log,stderr=subprocess.STDOUT,
                           timeout=max(180,len(planned)*ticks/12),check=True)
        finally:
            if server:
                server.shutdown()
                worker.join()
                server.server_close()
    summary = {"wall_sec":time.perf_counter()-started,"sha256":checksum(record)}
    if policy_factory:
        if getattr(policies, "runtime_device", None) == "cpu":
            summary["policy_device"] = "cpu"
        else:
            summary.update(gpu=policies.torch.cuda.get_device_name(), peak_cuda_reserved=policies.torch.cuda.max_memory_reserved())
    write_json(output/"run_summary.json",summary)
    return summary


def bot_contact(row):
    return [(bot["team"],bot["id"]) for bot in row["robots"] if bot["ball_contact"]]


def kick_actor(row):
    return ((row.get("kicking_team"),row.get("kicking_bot"))
            if row.get("last_kick_timestamp_ns")==row["timestamp_ns"] else None)


def passing_outcome(rows, trace):
    assignment = next((entry for entry in trace["trial"] if entry["event"]=="assignment"),None)
    result = dict(block=trace["episode_id"],arm=trace["mode"],team=trace["team"],
                  lane=(trace["episode_id"]//2)%3,encoder_seed=trace["encoder_seed"],
                  missed_ai_ticks=trace["missed_ai_ticks"],eligibility=trace.get("eligibility",{}),
                  defenders=trace.get("defenders",4),assignment_seed=trace.get("assignment_seed"))
    if assignment is None:
        result["outcome"] = "no_assignment"
        return result
    time_ns = assignment["timestamp_ns"]
    sender = assignment["team"],assignment["sender"]
    receiver = assignment["team"],assignment["assigned_receiver"]
    observed = [a for a in trace["observer"] if (a["team"],a["shooter"])==sender]
    commit = next(a for a in observed if a["timestamp_ns"]==time_ns)
    consistent = (commit["intended_receiver"]==receiver[1] and commit["sender_has_pass"] and commit["receiver_has_pass"])
    assert receiver[1] in assignment["candidates"]
    assert assignment["observed_until_ns"]<=time_ns-10*MS
    start = next(r for r in rows if r["timestamp_ns"]==time_ns)
    horizon = [r for r in rows if time_ns<r["timestamp_ns"]<=time_ns+2000*MS]
    assert len(horizon)==200
    sign = -1 if commit["team_frame_inverted"] else 1
    end = horizon[-1]
    possession = bot_contact(end)
    terminal_reasons = [e["reason"] for e in trace["trial"] if e["event"]=="cancelled"]
    result.update(assignment=assignment,roles_agree=consistent,
                  retained_possession=len(possession)==1 and possession[0][0]==sender[0]
                  and all(bot_contact(r)==possession for r in horizon[-3:]),
                  forward_progress_m=sign*(end["ball"]["position_m"][0]-start["ball"]["position_m"][0]),
                  changed_receiver=receiver[1]!=assignment["native_receiver"],cancellations=terminal_reasons,
                  outcome="aborted" if terminal_reasons else "no_sender_kick")
    kicks = [(i,kick_actor(r)) for i,r in enumerate(horizon) if kick_actor(r)]
    if not kicks:
        return result
    i,actor = kicks[0]
    if actor != sender:
        result.update(outcome="other_robot_kicked_first",outcome_ns=horizon[i]["timestamp_ns"])
        return result
    t_kick = horizon[i]["timestamp_ns"]
    pre = [a for a in observed if time_ns<=a["timestamp_ns"]<t_kick]
    latest = max(pre,key=lambda a:a["timestamp_ns"])
    result.update(sender_kick_ns=t_kick,last_pass=latest,kick_delay_ms=(t_kick-time_ns)/MS)
    if "target_field_m" in latest and "velocity_mps" in horizon[i]["ball"]:
        ball = horizon[i]["ball"]
        direction = np.array(latest["target_field_m"])-ball["position_m"][:2]
        velocity = np.array(ball["velocity_mps"][:2])
        norm = np.linalg.norm(direction)*np.linalg.norm(velocity)
        if norm:
            result["launch_error_deg"] = math.degrees(math.acos(np.clip((direction@velocity)/norm,-1,1)))
    if latest.get("intended_receiver") != receiver[1] or not latest.get("sender_has_pass"):
        result["outcome"] = "retargeted_or_aborted"
        return result

    streak = 0
    previous = None
    passive_opponent = False
    sender_clear = 0
    released = False
    for row in horizon[i+1:]:
        x,y,_ = row["ball"]["position_m"]
        if abs(x)>row["field_size_m"][0]/2 or abs(y)>row["field_size_m"][1]/2:
            result.update(outcome="out",outcome_ns=row["timestamp_ns"])
            return result
        contact = bot_contact(row)
        sender_clear = sender_clear+1 if sender not in contact else 0
        released |= sender_clear>=2
        bot = contact[0] if len(contact)==1 else None
        streak = streak+1 if bot is not None and bot==previous else int(bot is not None)
        previous = bot
        passive_opponent |= row.get("latest_collision_team") not in (None,sender[0])
        impulse = kick_actor(row)
        if bot and streak>=3:
            if bot == sender and not released:
                continue
            result["first_receiver"] = bot
            result["outcome_ns"] = row["timestamp_ns"]
            result["opponent_contact_before_outcome"] = passive_opponent
            result["outcome"] = ("controlled_reception" if bot==receiver else "interception"
                                 if bot[0]!=sender[0] else "other_teammate_or_sender")
            return result
        if impulse is not None:
            result["first_receiver"] = impulse
            result["outcome_ns"] = row["timestamp_ns"]
            result["opponent_contact_before_outcome"] = passive_opponent
            result["outcome"] = ("one_touch" if impulse==receiver and not passive_opponent else
                                 "interception" if impulse[0]!=sender[0] else "other_impulse")
            return result
    result["outcome"] = "unresolved"
    return result


def stats(rows):
    eligible = [r for r in rows if "assignment" in r]
    latency = [r["assignment"]["policy_latency_ms"] for r in eligible if r["arm"] not in ("NATIVE","ALTERNATE")]
    return {"starts":len(rows),"assigned":len(eligible),"outcomes":dict(Counter(r["outcome"] for r in rows)),
            "maximum_receiver_counts":dict(Counter(r["eligibility"].get("max_receivers",-1) for r in rows)),
            "sender_kicks":sum("sender_kick_ns" in r for r in eligible),
            "changed_receivers":sum(r["changed_receiver"] for r in eligible),
            "role_agreement":sum(r["roles_agree"] for r in eligible),
            "completed":sum(r["outcome"] in SUCCESS for r in eligible),
            "assigned_completion":(sum(r["outcome"] in SUCCESS for r in eligible)/len(eligible) if eligible else None),
            "possession_retained":sum(r["retained_possession"] for r in eligible),
            "mean_forward_progress_m":float(np.mean([r["forward_progress_m"] for r in eligible])) if eligible else None,
            "missed_ai_ticks":sum(r["missed_ai_ticks"] for r in rows),
            "cancellations":dict(Counter(reason for r in eligible for reason in r["cancellations"])),
            "latency_ms_p50_p95":np.quantile(latency,[.5,.95]).tolist() if latency else [],
            "score_statuses":dict(Counter(r["assignment"]["score_status"] for r in eligible))}


def contrasts(results, first, second):
    groups = sorted({row["block"] for row in results})
    entries = {(row["arm"],row["block"]):row for row in results}
    table = np.array([[[(r["outcome"] in SUCCESS),"assignment" in r]
                        for arm in (first,second) for r in [entries[arm,block]]] for block in groups],dtype=int)
    draws = table[np.random.default_rng(20261118).integers(len(groups),size=(5000,len(groups)))].sum(1)
    numerator, denominator = draws[:,:,0],draws[:,:,1]
    valid = (denominator>0).all(1)
    assigned = numerator[valid]/denominator[valid]
    all_starts_delta = (draws[:,0,0]-draws[:,1,0])/len(groups)
    actual = table.sum(0)
    return {"assigned_rate_difference":float(actual[0,0]/actual[0,1]-actual[1,0]/actual[1,1])
            if actual[:,1].min()>0 else None,
            "assigned_ci95":np.quantile(assigned[:,0]-assigned[:,1],[.025,.975]).tolist() if len(assigned) else None,
            "start_rate_difference":float((actual[0,0]-actual[1,0])/len(groups)),
            "start_ci95":np.quantile(all_starts_delta,[.025,.975]).tolist()}


def analyze(output):
    schedule_rows = json.loads((output/"schedule.json").read_text())
    results = [passing_outcome(rows,trace) for rows,trace in episodes_from_trace(output/"rollouts.jsonl.gz")]
    assert [(r["block"],r["arm"],r["encoder_seed"]) for r in results] == [
        (r["block"],r["arm"],r["encoder_seed"]) for r in schedule_rows]
    counts = {arm:stats([r for r in results if r["arm"]==arm]) for arm in ARMS if any(r["arm"]==arm for r in results)}
    effects = {}
    if len(counts)==4:
        effects = {arm:contrasts(results,"PRETRAINED",arm) for arm in ("STATE","RANDOM","NATIVE")}
    summary = {"arms":counts,"contrasts":effects}
    for subgroup,levels in (("encoder_seed",SEEDS),("team",("BLUE","YELLOW")),("lane",(0,1,2))):
        summary["by_"+subgroup] = {str(level):{arm:stats([r for r in results if r["arm"]==arm and r[subgroup]==level])
                                              for arm in counts} for level in levels}
    if not effects:
        by_block = {}
        for row in results:
            by_block.setdefault(row["block"],[]).append(row)
        discordant = sum((a["outcome"] in SUCCESS)!=(b["outcome"] in SUCCESS) for a,b in by_block.values())
        summary["native_repeat"] = {
            "blocks":len(by_block),
            "discordant_assignment":sum(("assignment" in a)!=("assignment" in b) for a,b in by_block.values()),
            "discordant_completion":discordant,
            "rough_paired_blocks_for_5pp_80pct":math.ceil((1.96+.842)**2*(discordant/len(by_block))/.05**2)
            if discordant else None,
        }
    write_json(output/"results.json",results)
    write_json(output/"metrics.json",summary)
    return summary
