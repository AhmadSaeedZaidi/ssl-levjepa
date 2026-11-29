"""Collect randomized native passes and fit action-conditional receiver heads."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import math
import random
import time

import numpy as np

from .coordination import (MS, SEEDS, checkpoint_encoder, encode_candidates, rgb_image,
                           state_features, state_snapshot)
from .coordination_sim import episodes_from_trace
from .experiment import checksum, write_json
from .layout import resolve_path
from .passing_experiment import (FrozenPolicies, SUCCESS, passing_outcome, run, schedule,
                                 simulate_schedule)

TICKS = 430
SPLITS = ("train", "validation", "test")


def block_split(block, first):
    """Keep all repeats together and balance each split across colors and lanes."""
    index = ((block-first)//6)%6
    return "validation" if index==4 else "test" if index==5 else "train"


def collection_schedule(first, blocks, repeats, defenders):
    rng = random.Random(202611181744+first)
    plan = []
    for block in range(first,first+blocks):
        for count in defenders:
            for _ in range(repeats):
                plan.append({"block":block,"arm":"NATIVE" if len(defenders)>1 else "UNIFORM",
                             "encoder_seed":SEEDS[(block//6)%3],"defenders":count,"short_trace":True,
                             "assignment_seed":rng.getrandbits(63)})
    rng.shuffle(plan)
    return plan


def collect(output, first, blocks, repeats, defenders, lombok):
    output = resolve_path(output)
    if blocks<1 or repeats<1 or any(n not in (2,3,4) for n in defenders) or len(set(defenders))!=len(defenders):
        raise ValueError("Pass collection requires unique defender counts 2, 3 or 4 and a positive budget")
    plan = collection_schedule(first,blocks,repeats,defenders)
    output.mkdir(parents=True,exist_ok=False)
    write_json(output/"protocol.json",{
        "first_block":first,"blocks":blocks,"repeats":repeats,"defenders":list(defenders),
        "split_policy":"groups of six blocks, four groups train then one validation and one test",
        "assignment":"uniform over current legal native receivers" if len(defenders)==1 else "native feasibility calibration",
        "target":"controlled reception or one-touch within two seconds, per assigned receiver",
        "pre_decision_history_frames":16,"guard_ms":10,"clock_ticks":TICKS})
    simulate_schedule(output,plan,lombok,TICKS)
    return scan(output)


def scan(output):
    protocol = json.loads((output/"protocol.json").read_text())
    planned = json.loads((output/"schedule.json").read_text())
    results = []
    for (rows,trace),run in zip(episodes_from_trace(output/"rollouts.jsonl.gz"),planned,strict=True):
        record = passing_outcome(rows,trace)
        assert (record["block"],record["arm"],record["defenders"],record["assignment_seed"]) == (
            run["block"],run["arm"],run["defenders"],run["assignment_seed"])
        record["split"] = block_split(record["block"],protocol["first_block"])
        if "assignment" in record and record["arm"]=="UNIFORM":
            assignment = record["assignment"]
            assert assignment["score_status"]=="uniform"
            assert assignment["propensity"] == 1/len(assignment["candidates"])
            assert assignment["assignment_seed"]==record["assignment_seed"]
        results.append(record)
    result = {}
    for count in protocol["defenders"]:
        group = [r for r in results if r["defenders"]==count]
        eligible = [r for r in group if "assignment" in r]
        result[str(count)] = {"starts":len(group),"assigned":len(eligible),
                              "sender_kicks":sum("sender_kick_ns" in r for r in eligible),
                              "completed":sum(r["outcome"] in SUCCESS for r in eligible),
                              "assigned_by_split":dict(Counter(r["split"] for r in eligible)),
                              "completed_by_split":dict(Counter(r["split"] for r in eligible if r["outcome"] in SUCCESS)),
                              "distinct_assigned_blocks":len({r["block"] for r in eligible}),
                              "missed_ai_ticks":sum(r["missed_ai_ticks"] for r in group)}
    write_json(output/"outcomes.json",results)
    write_json(output/"counts.json",result)
    return result


def past_frames(rows, timestamp):
    count = math.ceil(len(rows)*.3)
    indices = [math.floor(i*100/30+.5) for i in range(count)]
    history = [rows[i] for i in indices if i<len(rows) and rows[i]["timestamp_ns"]<=timestamp-10*MS][-16:]
    times = [r["timestamp_ns"] for r in history]
    if len(history)!=16 or any(b-a not in (30*MS,40*MS) for a,b in zip(times,times[1:])):
        raise ValueError("Decision lacks a causal 16-frame observation")
    return history


def decision_inputs(request, *, include_image_positions=True):
    rows = request["history"]
    times = [r["timestamp_ns"] for r in rows]
    if len(times)!=16 or times[-1]>request["timestamp_ns"]-10*MS:
        raise ValueError("Only past observed frames can be used")
    history = [state_snapshot(row) for row in rows]
    team = request["team"]
    sender = team,request["sender"]
    actors = {tuple(row[:2]):np.array(row[2:4]) for row in history[-1]["robots"]}
    candidates = sorted(key for key in actors if key[0]==team and key!=sender)
    options = {int(k):np.asarray(v) for k,v in request["pass_targets_field_m"].items()}
    if not set(options)==set(request["candidates"]) or not set(options)<={id_ for _,id_ in candidates}:
        raise ValueError("Native candidate set does not match its execution targets")
    legal = np.array([key[1] in options for key in candidates])
    opponent = np.stack([xy for key,xy in actors.items() if key[0]!=team])
    sign = 1 if team=="BLUE" else -1
    ball = np.asarray(history[-1]["ball"][:2])
    design = state_features(history,sender,candidates)
    geometry = np.zeros((len(candidates),9),dtype=np.float32)
    # The first native option is Sumatra's selected receiver, before random assignment.
    native = request["candidates"][0]
    for i,key in enumerate(candidates):
        if not legal[i]:
            continue
        target = options[key[1]]
        route = target-ball
        length = np.linalg.norm(route)
        fraction = np.clip((opponent-ball)@route/max(length**2,.001),0,1)
        clearance = np.linalg.norm(opponent-(ball+fraction[:,None]*route),axis=1).min()
        geometry[i] = np.r_[sign*route,sign*(target-actors[key]),length,clearance,
                            np.linalg.norm(opponent-target,axis=1).min(),
                            np.linalg.norm(target-actors[key]),key[1]==native]
    xy = None
    if include_image_positions:
        scale = 232/history[-1]["field_length"]
        xy = (np.stack([actors[key] for key in [sender,*candidates]])*[1,-1]*scale+128).astype(np.float32)
    return np.concatenate((design,geometry),axis=1),xy,legal,[idx for _,idx in candidates]


def render_frames(rows):
    from .dataset import encoded
    return np.stack([rgb_image(encoded(row)) for row in rows])


def examples(dataset):
    records = json.loads((dataset/"outcomes.json").read_text())
    requests, metadata = [], []
    for (rows,trace),record in zip(episodes_from_trace(dataset/"rollouts.jsonl.gz"),records,strict=True):
        assert trace["episode_id"]==record["block"] and trace["assignment_seed"]==record["assignment_seed"]
        if "assignment" not in record:
            continue
        a = record["assignment"]
        if record["arm"]!="UNIFORM":
            raise ValueError("Only uniform receiver assignments supply training targets")
        history = past_frames(rows,a["timestamp_ns"])
        requests.append({**a,"history":history})
        metadata.append({"block":record["block"],"rollout":record["assignment_seed"],"split":record["split"],
                         "outcome":record["outcome"],"completed":record["outcome"] in SUCCESS,
                         "propensity":a["propensity"],"assigned_receiver":a["assigned_receiver"],
                         "native_receiver":a["native_receiver"],"retained_possession":record["retained_possession"],
                         "forward_progress_m":record["forward_progress_m"],
                         "cutoff_ns":history[-1]["timestamp_ns"],"decision_ns":a["timestamp_ns"]})
    return requests,metadata


def extract_features(dataset, baseline, output):
    import torch
    from .receiver_probe import add_visual

    if (output/"features.npz").exists():
        return
    torch.set_num_threads(4)
    requests, metadata = examples(dataset)
    state,positions,legal,ids = zip(*(decision_inputs(r) for r in requests),strict=True)
    chosen = np.array([choices.index(row["assigned_receiver"]) for choices,row in zip(ids,metadata,strict=True)])
    native = np.array([choices.index(row["native_receiver"]) for choices,row in zip(ids,metadata,strict=True)])
    assert np.stack(legal)[np.arange(len(chosen)),chosen].all()
    model_pairs, hashes = {}, {}
    for seed in SEEDS:
        for arm in ("random","pretrained"):
            tag = f"{arm}_{seed}"
            model_pairs[tag],weights = checkpoint_encoder(baseline/"seeds"/str(seed)/"training",arm)
            hashes[tag] = {"checkpoint":str(weights),"sha256":checksum(weights)}
    features = {tag:[] for tag in model_pairs}
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    with ThreadPoolExecutor(max_workers=4) as pool:
        for offset in range(0,len(requests),16):
            chunk = requests[offset:offset+16]
            frames = torch.from_numpy(np.stack(list(pool.map(render_frames,(r["history"] for r in chunk)))))
            xy = np.stack(positions[offset:offset+len(chunk)])
            for tag,model in model_pairs.items():
                features[tag].append(add_visual(encode_candidates(model,frames,xy)))
            print(f"Outcome features {offset+len(chunk)}/{len(requests)}",flush=True)
    wall = time.perf_counter()-started
    np.savez_compressed(output/"features.npz",state=np.stack(state),legal=np.stack(legal),chosen=chosen,native=native,
                        **{k:np.concatenate(v) for k,v in features.items()})
    write_json(output/"cohort.json",metadata)
    write_json(output/"extraction.json",dict(checkpoints=hashes,wall_sec=wall,clips=len(requests),
               peak_cuda_reserved=torch.cuda.max_memory_reserved(),dataset_sha256=checksum(dataset/"rollouts.jsonl.gz")))


def fit_binary(x, y, penalty):
    center = x.mean(axis=0)
    scale = np.maximum(x.std(axis=0),1e-7)
    try:
        from sklearn.linear_model import LogisticRegression
    except ModuleNotFoundError as error:
        if error.name != "sklearn":
            raise
        # The state-only Windows runtime already provides Torch, including a CPU optimizer.
        import torch

        design = torch.as_tensor((x-center)/scale, dtype=torch.float64)
        outcomes = torch.as_tensor(y, dtype=torch.float64)
        weight = torch.zeros(design.shape[1], dtype=torch.float64, requires_grad=True)
        bias = torch.zeros((), dtype=torch.float64, requires_grad=True)
        optimizer = torch.optim.LBFGS([weight, bias], max_iter=200, line_search_fn="strong_wolfe")

        def objective():
            optimizer.zero_grad()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(design @ weight + bias, outcomes)
            loss = loss + (penalty / 2) * weight.square().sum()
            loss.backward()
            return loss

        optimizer.step(objective)
        return center, scale, weight.detach().numpy(), bias.item()

    model = LogisticRegression(C=1/(len(y)*penalty),max_iter=1000)
    model.fit((x-center)/scale,y)
    return center,scale,model.coef_[0],model.intercept_[0]


def probability(x, model):
    center,scale,w,bias = model
    logits = ((x-center)/scale)@w+bias
    exp = np.exp(-np.abs(logits))
    return np.where(logits >= 0, 1/(1+exp), exp/(1+exp))


def scores(p, y):
    p = np.clip(p,1e-9,1-1e-9)
    return {"n":len(y),"positives":int(sum(y)),"log_loss":float(np.mean(-np.where(y,np.log(p),np.log1p(-p)))),
            "brier":float(np.mean((p-y)**2))}


def logged_value(matches, success, propensity, groups):
    """Self-normalized inverse propensity estimate, with layout-cluster uncertainty."""
    weighted = matches/propensity
    aggregate = np.array([[weighted[groups==g].sum(),(weighted[groups==g]*success[groups==g]).sum()]
                          for g in np.unique(groups)])
    sampled = aggregate[np.random.default_rng(202611181745).integers(len(aggregate),size=(3000,len(aggregate)))].sum(1)
    sampled = sampled[sampled[:,0]>0]
    return {"matched":int(matches.sum()),"examples":len(matches),
            "estimate":float((weighted*success).sum()/weighted.sum()) if matches.any() else None,
            "ci95":np.quantile(sampled[:,1]/sampled[:,0],[.025,.975]).tolist() if len(sampled) else None}


def fit(dataset, baseline, output):
    from sklearn.model_selection import GroupKFold
    from threadpoolctl import threadpool_limits

    dataset,baseline,output = map(resolve_path,(dataset,baseline,output))
    output.mkdir(parents=True,exist_ok=True)
    if (output/"metrics.json").exists():
        raise FileExistsError(output/"metrics.json")
    extract_features(dataset,baseline,output)
    rows = json.loads((output/"cohort.json").read_text())
    f = np.load(output/"features.npz")
    chosen,native,legal = (f[name] for name in ("chosen","native","legal"))
    split = np.array([r["split"] for r in rows])
    y = np.array([r["completed"] for r in rows],dtype=np.int64)
    groups = np.array([r["block"] for r in rows])
    prop = np.array([r["propensity"] for r in rows])
    train,val,test = (split==s for s in SPLITS)
    if np.unique(y[train]).size!=2 or len(np.unique(groups[train]))<4 or not val.any() or not test.any():
        raise ValueError("Need training outcomes from both classes and grouped validation/test decisions")
    assert len(np.unique(groups)) == sum(len(np.unique(groups[split==s])) for s in SPLITS)
    folds = list(GroupKFold(n_splits=4).split(f["state"][train],groups=groups[train]))
    designs = {"state":f["state"].astype(np.float64)}
    for seed in SEEDS:
        for arm in ("random","pretrained"):
            tag = f"{arm}_{seed}"
            designs[f"state_{tag}"] = np.concatenate((designs["state"],f[tag]),axis=2)
    summary = {"constant_train_rate":{s:scores(np.full(mask.sum(),y[train].mean()),y[mask])
                   for s,mask in zip(SPLITS,(train,val,test),strict=True)}}
    summary["native_logged_value"] = logged_value((native==chosen)[test],y[test],prop[test],groups[test])
    predictions = {}
    with threadpool_limits(limits=2):
        for name,design in designs.items():
            performed = design[np.arange(len(chosen)),chosen]
            x, target = performed[train],y[train]
            penalties = (.01,.1,1.,10.)
            risks = {}
            for penalty in penalties:
                errors = []
                for tr, held in folds:
                    fitted = fit_binary(x[tr],target[tr],penalty)
                    errors.append(scores(probability(x[held],fitted),target[held])["log_loss"]*len(held))
                risks[penalty] = sum(errors)/len(x)
            fitted = fit_binary(x,target,min(risks,key=risks.get))
            all_p = probability(design,fitted)
            p = all_p[np.arange(len(chosen)),chosen]
            action = np.where(legal,all_p,-np.inf).argmax(1)
            predictions[f"{name}_probability"] = all_p
            predictions[f"{name}_action"] = action
            summary[name] = {s:scores(p[mask],y[mask]) for s,mask in zip(SPLITS,(train,val,test),strict=True)}
            summary[name]["cv_log_loss"] = risks
            summary[name]["selected_penalty"] = min(risks,key=risks.get)
            summary[name]["test_logged_value"] = logged_value((action==chosen)[test],y[test],prop[test],groups[test])
            summary[name]["test_agrees_with_native"] = int((action[test]==native[test]).sum())
            np.savez_compressed(output/f"ranker_{name}.npz",**dict(zip(("center","scale","w","bias"),fitted,strict=True)))
            print(name,summary[name]["test"],flush=True)
    for arm in ("random","pretrained"):
        summary[f"{arm}_vs_state_test_choices"] = {str(s):int(
            (predictions[f"state_{arm}_{s}_action"][test]!=predictions["state_action"][test]).sum()) for s in SEEDS}
    np.savez_compressed(output/"predictions.npz",split=split,y=y,chosen=chosen,native=native,**predictions)
    write_json(output/"metrics.json",summary)
    return summary


class FrozenOutcomePolicies(FrozenPolicies):
    def choose(self, request):
        from .receiver_probe import add_visual

        design,xy,legal,ids = decision_inputs(request)
        mode = request["mode"]
        tag, status = "state", "state"
        if mode!="STATE":
            key = mode.lower(),request["seed"]
            frames = self.torch.from_numpy(render_frames(request["history"])[None])
            raw = encode_candidates(self.models[key],frames,xy[None])
            design = np.concatenate((design,add_visual(raw)[0]),axis=1)
            tag, status = f"state_{key[0]}_{key[1]}", "vision"
        # A receiver-independent intercept cancels when choosing the best of the legal options.
        center,scale,weight = self.ranking[tag]
        logits = ((design-center)/scale)@weight
        winner = int(np.where(legal,logits,-np.inf).argmax())
        return {"receiver":ids[winner],"status":status,"last_observed_ns":request["history"][-1]["timestamp_ns"],
                "candidate_logits":{idx:float(score) for idx,score,ok in zip(ids,logits,legal,strict=True) if ok}}


def evaluate(output, dataset, baseline, heads, lombok, first, blocks):
    output,dataset,baseline,heads = map(resolve_path,(output,dataset,baseline,heads))
    source = json.loads((dataset/"protocol.json").read_text())
    seen = set(range(source["first_block"],source["first_block"]+source["blocks"]))
    if seen & set(range(first,first+blocks)):
        raise ValueError("Live evaluation blocks must be disjoint from outcome-training blocks")
    defenders, = source["defenders"]
    planned = [{**row,"defenders":defenders,"short_trace":True} for row in schedule(first,blocks,False)]
    return run(output,baseline,heads,lombok,first,blocks,ticks=TICKS,planned=planned,
               policy_factory=lambda:FrozenOutcomePolicies(baseline,heads),
               warmup_trace=dataset/"rollouts.jsonl.gz")
