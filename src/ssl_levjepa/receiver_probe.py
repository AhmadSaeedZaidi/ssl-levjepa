"""Fit a shared candidate ranker and score the frozen receiver pilot."""
from collections import Counter
import json
import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from .coordination import SEEDS, events_from
from .experiment import checksum, write_json

PENALTIES = (.01, .1, 1., 10.)
CLASSES = ("teammate", "opponent", "other")


def add_visual(raw):
    bot, sender, scene = np.split(raw,3,axis=2)
    return np.concatenate((bot,bot*sender,bot*scene),axis=2)


def model_fit(x, y, penalty):
    """One learned coefficient vector shared by all candidate slots."""
    center = x.mean((0,1))
    scale = np.maximum(x.std((0,1)),1e-7)
    z = np.ascontiguousarray((x-center)/scale)
    n, k, d = z.shape
    design = z.reshape(n*k,d)
    rows = np.arange(n)

    def loss(w):
        logits = (design @ w).reshape(n,k)
        prob = softmax(logits,axis=1)
        nll = -np.log(np.maximum(prob[rows,y],1e-40)).mean()
        prob[rows,y] -= 1
        grad = (design.T @ prob.ravel())/n + penalty*w
        return nll + penalty*(w@w)/2,grad

    optimum = minimize(loss,np.zeros(d),method="L-BFGS-B",jac=True,
                       options={"maxiter":600,"gtol":1e-6,"ftol":1e-9})
    if not optimum.success:
        raise RuntimeError(optimum.message)
    return optimum.x, center, scale


def rank_predict(x, model):
    w, center, scale = model
    return softmax(((x-center)/scale) @ w,axis=1)


def nll(probs, target):
    return -np.log(np.maximum(probs[np.arange(len(target)),target],1e-40))


def score(probs, target):
    selected = probs[np.arange(len(target)),target,None]
    first = (probs>selected).sum(axis=1)+1
    ties = (probs==selected).sum(axis=1)
    rr = [np.mean(1/np.arange(start,start+count)) for start,count in zip(first,ties,strict=True)]
    return dict(n=len(target),log_loss=float(nll(probs,target).mean()),
                top1=float(np.mean((first==1)/ties)),mrr=float(np.mean(rr)))


def outcome_model(x,y,penalty):
    center = x.mean(0)
    scale = np.maximum(x.std(0),1e-7)
    model = LogisticRegression(C=1/(len(x)*penalty),max_iter=1000)
    model.fit((x-center)/scale,y)
    return model,center,scale


def select(x,y,groups,fitter,predict):
    folds = list(GroupKFold(n_splits=4).split(x,groups=groups))
    errors = {}
    for penalty in PENALTIES:
        losses = [nll(predict(x[held],fitter(x[fit],y[fit],penalty)),y[held]) for fit,held in folds]
        errors[penalty] = float(np.concatenate(losses).mean())
    best = min(errors,key=errors.get)
    return fitter(x,y,best), best, errors


def paired(losses,reference,groups):
    delta = np.stack([a-b for a,b in zip(losses,reference,strict=True)])
    unique = sorted(set(groups))
    ids = [np.flatnonzero(groups==group) for group in unique]
    rng = np.random.default_rng(20261118)
    sampled = rng.integers(0,len(ids),size=(2000,len(ids)))
    matrix = np.array([delta[:,i].mean(0).sum() for i in ids])
    sizes = np.array([len(i) for i in ids])
    draws = matrix[sampled].sum(axis=1)/sizes[sampled].sum(axis=1)
    return {"trained_minus_reference_log_loss":float(delta.mean()),
            "seed_deltas":delta.mean(axis=1).tolist(),"sessions":dict(zip(unique,sizes.tolist())),
            "cluster_ci95":np.quantile(draws,[.025,.975]).tolist(),
            "leave_one_session_out":{group:float(delta[:,groups!=group].mean()) for group in unique}}


def fit(output):
    if (output/"metrics.json").exists():
        raise FileExistsError(output/"metrics.json")
    events = [e for e in events_from(output) if e["tracking_exclusion"] is None and e["outcome"]!="another_kick"]
    keys = [e["event"] for e in events]
    state = np.load(output/"observations.npz")["state"][[e["feature_index"] for e in events]].astype(np.float64)
    labels = np.array([e["candidate_order"].index(e["receiver"]) if e["outcome"]=="teammate" else
                       5+int(e["outcome"]!="opponent") for e in events])
    split = np.array([e["split"] for e in events])
    groups = np.array([e["session"] for e in events])
    assert not (set(groups[split=="train"]) & set(groups[split=="validation"]))
    train = split=="train"
    validation = split=="validation"
    receiver = labels<5
    train_recv, val_recv = train & receiver, validation & receiver
    outcome = np.where(receiver,0,labels-4)

    def outcome_predict(x, fitted):
        model,center,scale = fitted
        assert np.array_equal(model.classes_,[0,1,2])
        return model.predict_proba((x-center)/scale)

    observed_xy = np.load(output/"observations.npz")["xy"][[e["feature_index"] for e in events]]
    d = np.linalg.norm(observed_xy[:,1:]-observed_xy[:,:1],axis=2)
    nearest = np.full((len(keys),5),.025)
    nearest[np.arange(len(keys)),d.argmin(1)] = .9
    uniform = np.full_like(nearest,.2)
    predictions = {"uniform":uniform,"nearest":nearest}
    summary = {arm:score(pred[val_recv],labels[val_recv]) for arm,pred in predictions.items()}
    telemetry = {}
    with threadpool_limits(limits=2):
        designs = {"state":state}
        for seed in SEEDS:
            for kind in ("random","pretrained"):
                tag = f"{kind}_{seed}"
                file = np.load(output/f"{tag}.npz")
                assert file["events"].tolist() == keys
                telemetry[tag] = json.loads(file["telemetry"].item())
                image = add_visual(file["features"]).astype(np.float64)
                designs[f"rgb_{tag}"] = image
                designs[f"state_{tag}"] = np.concatenate((state,image),axis=2)
        rng = np.random.default_rng(20261118)
        shuffle = labels[train_recv].copy()
        rng.shuffle(shuffle)
        for arm, design in designs.items():
            fitted, penalty, cv = select(design[train_recv],labels[train_recv],groups[train_recv],model_fit,rank_predict)
            pred = rank_predict(design,fitted)
            perm = np.array([3,2,4,0,1])
            np.testing.assert_allclose(rank_predict(design[:,perm],fitted),pred[:,perm],atol=1e-10)
            predictions[arm] = pred
            # Shared conditional distribution times a separate three-way outcome gate.
            # Symmetric candidate mean/max features have no positional slot IDs.
            context = np.concatenate((design.mean(1),design.max(1)),axis=1)
            gate, gate_penalty, outcome_cv = select(context[train],outcome[train],groups[train],outcome_model,outcome_predict)
            gate_prob = outcome_predict(context,gate)
            joint = np.c_[pred*gate_prob[:,:1],gate_prob[:,1:]]
            predictions[arm+"_joint"] = joint
            recall = {name:float(np.mean(gate_prob[validation & (outcome==i)].argmax(1)==i))
                      if (validation & (outcome==i)).any() else None for i,name in enumerate(CLASSES)}
            summary[arm] = dict(**score(pred[val_recv],labels[val_recv]),penalty=penalty,receiver_cv=cv,
                joint_log_loss=float(nll(joint[validation],labels[validation]).mean()),joint_n=int(validation.sum()),
                outcome_recall=recall,outcome_penalty=gate_penalty,outcome_cv=outcome_cv)
            np.savez_compressed(output/f"ranker_{arm}.npz",w=fitted[0],center=fitted[1],scale=fitted[2],
                                gate_w=gate[0].coef_,gate_bias=gate[0].intercept_,gate_center=gate[1],gate_scale=gate[2])
            if arm in ("state","state_pretrained_42"):
                null, _, _ = select(design[train_recv],shuffle,groups[train_recv],model_fit,rank_predict)
                summary[arm]["shuffled_training_labels"] = score(rank_predict(design[val_recv],null),labels[val_recv])
            print(arm,summary[arm]["log_loss"],summary[arm]["top1"],flush=True)
    loss = {k:nll(v[val_recv],labels[val_recv]) for k,v in predictions.items() if not k.endswith("_joint")}
    contrast = {"primary_state_plus_vision":paired([loss[f"state_pretrained_{s}"] for s in SEEDS],
                                                  [loss[f"state_random_{s}"] for s in SEEDS],groups[val_recv]),
                "practical_state_baseline":paired([loss[f"state_pretrained_{s}"] for s in SEEDS],
                                                   [loss["state"]]*len(SEEDS),groups[val_recv]),
                "rgb_only":paired([loss[f"rgb_pretrained_{s}"] for s in SEEDS],
                                  [loss[f"rgb_random_{s}"] for s in SEEDS],groups[val_recv])}
    np.savez_compressed(output/"predictions.npz",event=keys,label=labels,split=split,**predictions)
    result = dict(models=summary,contrasts=contrast,checkpoint_extraction=telemetry,
                  cohort_sha256=checksum(output/"events.jsonl"),observation_sha256=checksum(output/"observations.npz"),
                  counts={s:dict(Counter(e["outcome"] for e in events if e["split"]==s))
                          for s in ("train","validation")},
                  validation_reception_sessions=dict(Counter(groups[val_recv])),
                  test_used=False)
    write_json(output/"metrics.json",result)
    return result
