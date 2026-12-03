"""Build and run a narrow receiver-selection overlay against the pinned Sumatra release."""
import gzip
import json
import math
import os
import subprocess

from .experiment import checksum, write_json
from .simulator import (SUMATRA_COMMIT, SUMATRA_RUNTIME, SUMATRA_SOURCE,
                        JAVA_SOURCE, _download, _prepare_runtime, _run)

JAVA_DIR = JAVA_SOURCE.parent
SOURCE = "modules/moduli-ai/src/main/java/edu/tigers/sumatra/ai"
LOMBOK_URL = "https://repo.maven.apache.org/maven2/org/projectlombok/lombok/1.18.38/lombok-1.18.38.jar"
LOMBOK_SHA = "1e1e427c36ff63c44fd30ef292d9e773ea3154460ab6265d3fed7e6f5bc50fb9"


def native_source(relative):
    return _run(["git","show",f"{SUMATRA_COMMIT}:{SOURCE}/{relative}"],cwd=SUMATRA_SOURCE,
                capture_output=True).stdout


def replace_one(source, old, new):
    if source.count(old) != 1:
        raise RuntimeError(f"Pinned Sumatra adapter anchor changed: {old!r}")
    return source.replace(old,new,1)


def compile_overlay(output, lombok=None, *, support=False, java="java", prepare_runtime=True, stable_bot_id_hash=False,
                    seeded_pathfinder=False, ordered_pass_sampling=False, strategy=False):
    if strategy and not support:
        raise ValueError("The strategy runner requires the native support recording helpers")
    if prepare_runtime:
        _prepare_runtime()
    sources = output/"overlay_sources"
    sources.mkdir(exist_ok=True)
    classes = output/"classes"
    classes.mkdir(exist_ok=True)
    lombok = lombok or output/"lombok-1.18.38.jar"
    if not lombok.exists():
        _download(LOMBOK_URL,lombok)
    if checksum(lombok) != LOMBOK_SHA:
        raise RuntimeError(f"Unexpected Lombok SHA-256: {lombok}")
    edits = {}
    metis = native_source("metis/Metis.java")
    edits["Metis.java"] = replace_one(metis, "\t\tvar ballHandlingSkillMovementCalc", """
        offensiveActionsCalc.setExperimentPassSelection(passTargetSelectionCalc, passTargetRatingCalc);
\t\tvar ballHandlingSkillMovementCalc""".lstrip("\n"))

    edits["Metis.java"] = replace_one(edits["Metis.java"],
        "connect(TacticalFieldBuilder::selectedPasses, passTargetSelectionCalc::getSelectedPasses);",
        "connect(TacticalFieldBuilder::selectedPasses, passTargetSelectionCalc::experimentPassHistory);")

    actions = native_source("metis/offense/action/OffensiveActionsCalc.java")
    actions = replace_one(actions,"\t@Getter\n\tprivate Map<BotID, RatedOffensiveAction> offensiveActions;", """
    private edu.tigers.sumatra.ai.metis.pass.PassSelectionCalc experimentPassSelection;
    private edu.tigers.sumatra.ai.metis.pass.PassRatingCalc experimentPassRating;

    public void setExperimentPassSelection(edu.tigers.sumatra.ai.metis.pass.PassSelectionCalc passSelection,
            edu.tigers.sumatra.ai.metis.pass.PassRatingCalc passRating)
    {
        experimentPassSelection = passSelection;
        experimentPassRating = passRating;
    }

\t@Getter
\tprivate Map<BotID, RatedOffensiveAction> offensiveActions;""".lstrip("\n"))
    edits["OffensiveActionsCalc.java"] = replace_one(actions,"\t\t\tvar bestAction = findOffensiveActions(botId);", """
            var origin = kickOrigins.get().get(botId);
            var bestAction = ssl.levjepa.ReceiverTrial.apply(getAiFrame(), botId, findOffensiveActions(botId),
                () -> experimentPassSelection.experimentReceiverOptions(origin),
                pass -> experimentPassSelection.experimentRememberPass(origin, pass),
                receiver -> experimentPassSelection.experimentReceiverLoss(
                    origin, receiver, experimentPassRating.getPassesRated()));""".lstrip("\n"))

    selector = native_source("metis/pass/PassSelectionCalc.java")
    selector = replace_one(selector, "\tprivate Map<KickOrigin, RatedPass> selectedPasses;",
        """\tprivate Map<KickOrigin, RatedPass> selectedPasses;
    private final Map<KickOrigin, RatedPass> experimentHistory = new HashMap<>();""")
    selector = replace_one(selector, "\t\tselectedPasses = Map.of();",
        "\t\texperimentHistory.clear();\n\t\tselectedPasses = Map.of();")
    selector = replace_one(selector, "\t\tselectedPasses = Collections.unmodifiableMap(selectPasses());",
        "\t\texperimentHistory.clear();\n\t\tselectedPasses = Collections.unmodifiableMap(selectPasses());")
    edits["PassSelectionCalc.java"] = replace_one(selector, "\tprivate RatedPass selectPass(List<RatedPass> passes, RatedPass oldPass)", """
    // Publish the experimental choice for the next frame without changing this frame's native ranking.
    public Map<KickOrigin, RatedPass> experimentPassHistory()
    {
        if (experimentHistory.isEmpty()) return selectedPasses;
        var history = new HashMap<>(selectedPasses);
        history.putAll(experimentHistory);
        return Collections.unmodifiableMap(history);
    }

    public void experimentRememberPass(KickOrigin origin, RatedPass pass)
    {
        if (origin == null || !ratedPasses.get().getOrDefault(origin, List.of()).contains(pass))
            throw new IllegalArgumentException("Experimental history requires a currently filtered pass");
        if (!pass.equals(selectedPasses.get(origin))) experimentHistory.put(origin, pass);
    }

    public String experimentReceiverLoss(KickOrigin origin, edu.tigers.sumatra.ids.BotID receiver,
            Map<KickOrigin, List<RatedPass>> beforeRotationFilter)
    {
        if (origin == null) return "no_kick_origin";
        if (!experimentContainsReceiver(beforeRotationFilter, origin, receiver)) return "no_generated_target";
        if (!experimentContainsReceiver(ratedPasses.get(), origin, receiver)) return "rotation_timing";
        return "selection_threshold";
    }

    private boolean experimentContainsReceiver(Map<KickOrigin, List<RatedPass>> passes, KickOrigin origin,
            edu.tigers.sumatra.ids.BotID receiver)
    {
        return passes.getOrDefault(origin, List.of()).stream().anyMatch(p -> p.getPass().getReceiver().equals(receiver));
    }

    public List<RatedPass> experimentReceiverOptions(KickOrigin origin)
    {
        if (origin == null) return List.of();
        var candidates = ratedPasses.get().getOrDefault(origin, List.of());
        var prior = getPreviousPasses();
        var oldPass = getPreviousKickOrigin(prior, origin).map(prior::get).orElse(null);
        var groups = candidates.stream().collect(java.util.stream.Collectors.groupingBy(
                entry -> entry.getPass().getReceiver()));
        var options = new java.util.ArrayList<RatedPass>();
        var selected = getSelectedPasses().get(origin);
        if (selected != null) options.add(selected);
        groups.values().stream().map(group -> selectPass(group, oldPass))
                .filter(java.util.Objects::nonNull).forEach(options::add);
        return options;
    }

\tprivate RatedPass selectPass(List<RatedPass> passes, RatedPass oldPass)""".lstrip("\n"))
    if support:
        support_play = native_source("pandora/plays/match/SupportPlay.java")
        support_play = replace_one(support_play, "\t\tfor (var role : findRoles(SupportRole.class))",
            "\t\tssl.levjepa.SupportTrial.prepare(getAiFrame().getBaseAiFrame(), "
            "findRoles(SupportRole.class).stream().map(ARole::getBotID).toList());\n"
            "\t\tfor (var role : findRoles(SupportRole.class))")
        edits["SupportPlay.java"] = replace_one(support_play, "role.setTarget(target);",
            "role.setTarget(ssl.levjepa.SupportTrial.apply(getAiFrame().getBaseAiFrame(), role.getBotID(), target));")
    if strategy:
        edits["Metis.java"] = replace_one(edits["Metis.java"], "\t\tcalculators.forEach(c -> c.calculate(baseAiFrame));",
            "\t\tssl.levjepa.PlaySelector.onFrame(baseAiFrame);\n\t\tcalculators.forEach(c -> c.calculate(baseAiFrame));")
        edits["OffensiveActionsCalc.java"] = replace_one(edits["OffensiveActionsCalc.java"],
            "return bestAction;", "return ssl.levjepa.PlaySelector.offense(getAiFrame(), bestAction, actions);")
        assignments = native_source("metis/support/SupportBehaviorAssignmentCalc.java")
        assignments = replace_one(assignments, "for (ESupportBehavior behavior : ESupportBehavior.values())",
                                  "for (ESupportBehavior behavior : ssl.levjepa.PlaySelector.supportOrder(getAiFrame()))")
        edits["SupportBehaviorAssignmentCalc.java"] = replace_one(assignments,
            "(BotID botId) -> getViability(behavior, botId)", """(BotID botId) -> {
                        var target = viabilityMap.get().get(botId).get(behavior).getPosition();
                        return ssl.levjepa.PlaySelector.supportScore(getAiFrame(), getViability(behavior, botId),
                                target.x(), target.y());
                    }""")
    if stable_bot_id_hash:
        source = "modules/common/src/main/java/edu/tigers/sumatra/ids/BotID.java"
        bot_id = _run(["git", "show", f"{SUMATRA_COMMIT}:{source}"], cwd=SUMATRA_SOURCE, capture_output=True).stdout
        edits["BotID.java"] = replace_one(bot_id, "teamColor.hashCode()", "teamColor.ordinal()")
    if seeded_pathfinder:
        source = "modules/sumatra-pathfinder/src/main/java/edu/tigers/sumatra/pathfinder/subdestgen/SubDestRndGenerator.java"
        generator = _run(["git", "show", f"{SUMATRA_COMMIT}:{source}"], cwd=SUMATRA_SOURCE, capture_output=True).stdout
        edits["SubDestRndGenerator.java"] = replace_one(generator, "new Random()", "new Random(20261130L)")
    if ordered_pass_sampling:
        generator = native_source("metis/pass/PassGenerator.java")
        edits["PassGenerator.java"] = replace_one(generator, "return consideredBots.stream()",
                                                   "return consideredBots.stream().sorted(BotID.getComparator())")
        calc = native_source("metis/pass/PassGenerationCalc.java")
        edits["PassGenerationCalc.java"] = replace_one(calc, "kickOrigins.get().values().stream()",
                "kickOrigins.get().values().stream().sorted(java.util.Comparator.comparing(KickOrigin::getShooter))")
    emitted = []
    for filename, code in edits.items():
        path = sources/filename
        path.write_text(code,encoding="utf-8")
        emitted.append(path)
    jars = sorted((SUMATRA_RUNTIME/"lib").glob("*.jar"))
    cp = os.pathsep.join(str(p) for p in [*jars,lombok])
    input_files = [*emitted,JAVA_SOURCE,*(JAVA_DIR/name for name in
                  ("ReceiverTrial.java","CoordinationSmoke.java","ControlledPass.java","PassingPolicy.java","TacticalStarts.java"))]
    if support:
        input_files.extend(JAVA_DIR / name for name in ("SupportTrial.java", "SupportPolicy.java", "SupportResetProbe.java",
                                                      "NativeOnnxScorer.java", "SupportFeatures.java", "DeadlineSupportPolicy.java"))
    if strategy:
        input_files.extend(JAVA_DIR / name for name in (
            "PlaySelector.java", "PlayInference.java", "PlaySelectorRollout.java", "PlayWarmupReplay.java", "StickyPlay.java"))
    preview = ["--enable-preview", "--release", "21"] if support else []
    _run([str(java),"--add-modules","jdk.unsupported","-m","jdk.compiler/com.sun.tools.javac.Main",
          *preview,
          "-cp",cp,"-processorpath",str(lombok),
          "-processor","lombok.launch.AnnotationProcessorHider$AnnotationProcessor","-d",str(classes),
          *map(str,input_files)])
    write_json(output/"build.json",{"sumatra_pin":SUMATRA_COMMIT,"lombok_sha256":LOMBOK_SHA,
                                    "compiler_sources":{p.name:checksum(p) for p in input_files}})
    return classes


def smoke(output, mode, start, episodes, ticks, lombok=None, controlled=False):
    output.mkdir(parents=True,exist_ok=True)
    destination = (output/f"{mode.lower()}_{start}.jsonl.gz").resolve()
    logfile = output/f"{mode.lower()}_{start}.log"
    if destination.exists() or logfile.exists():
        raise FileExistsError(f"Select a new smoke replicate: {destination}")
    classes = compile_overlay(output, lombok)
    cp = os.pathsep.join([str(classes.resolve()),str(SUMATRA_RUNTIME/"lib"/"*")])
    command = ["java","-Xmx3g","-cp",cp,"CoordinationSmoke",str(destination),mode,str(start),str(episodes),str(ticks)]
    if controlled:
        command.append("controlled")
    with logfile.open("x",encoding="utf-8") as stream:
        subprocess.run(command,cwd=SUMATRA_RUNTIME,stdout=stream,stderr=subprocess.STDOUT,
                       timeout=max(180,episodes*ticks/20),check=True)
    return {"records":str(destination),"log":str(logfile),"sha256":checksum(destination)}


def episodes_from_trace(path):
    rows = []
    with gzip.open(path,"rt",encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["type"] == "physics":
                rows.append(row)
            else:
                assert row["type"] == "episode_trace" and rows
                assert all(r["episode_id"]==row["episode_id"] for r in rows)
                yield rows,row
                rows = []
    if rows:
        raise ValueError(f"Missing episode trace at the end of {path}")


def inspect_smoke(output):
    from .coordination import MS, reception

    trials = []
    for source in sorted(output.rglob("*.jsonl.gz")):
        for rows,trace in episodes_from_trace(source):
            result = dict(source=str(source.relative_to(output)),episode=trace["episode_id"],
                          mode=trace["mode"],team=trace["team"],snapshot_seed=trace["seed"],
                          ai_observations=len(trace["observer"]))
            assignment = next((r for r in trace["trial"] if r["event"]=="assignment"),None)
            if assignment is not None:
                tick = assignment["timestamp_ns"]
                sender = assignment["team"],assignment["sender"]
                ai = [a for a in trace["observer"] if (a["team"],a["shooter"])==sender]
                commit = next(a for a in ai if a["timestamp_ns"]==tick)
                sign = -1 if commit["team_frame_inverted"] else 1
                assert all(math.isclose(m,mm*sign/1000,abs_tol=1e-8)
                           for m,mm in zip(commit["target_field_m"],commit["target_team_mm"],strict=True))
                assert commit["intended_receiver"]==assignment["assigned_receiver"]
                assert commit["sender_has_pass"] and commit["receiver_has_pass"]
                assert (assignment["native_receiver"]==assignment["assigned_receiver"]) == (trace["mode"]=="NATIVE")
                result.update(assignment=assignment,commit=commit,termination=trace["trial"][1:])
                kick = next((r for r in trace["trial"] if r["event"]=="sender_kick"
                             and r["timestamp_ns"]<=tick+2000*MS),None)
                if kick is not None:
                    i = next(i for i,r in enumerate(rows) if r["timestamp_ns"]==kick["timestamp_ns"])
                    k = rows[i]
                    assert (k["kicking_team"],k["kicking_bot"]) == sender
                    previous_ai = [a for a in ai if tick<=a["timestamp_ns"]<k["timestamp_ns"]]
                    pre = max(previous_ai,key=lambda a:a["timestamp_ns"])
                    end = max(j for j,r in enumerate(rows) if r["timestamp_ns"]<=tick+2000*MS)
                    event = reception(rows,i,end,sender,{r["last_kick_timestamp_ns"] for r in rows}-{None})
                    result.update(physics_kick_ns=k["timestamp_ns"],last_pre_kick_action=pre,
                                  observed_outcome=event,full_followup=rows[-1]["timestamp_ns"]>=tick+2000*MS)
                    if event[0]=="another_kick":
                        next_kick = next(r for r in rows if r["timestamp_ns"]==event[2])
                        result["next_kicking_robot"] = [next_kick.get("kicking_team"),next_kick.get("kicking_bot")]
                    if "target_field_m" in pre:
                        direction = [a-b for a,b in zip(pre["target_field_m"],k["ball"]["position_m"])]
                        velocity = k["ball"]["velocity_mps"][:2]
                        norm = math.hypot(*direction)*math.hypot(*velocity)
                        if norm:
                            cosine = sum(a*b for a,b in zip(direction,velocity,strict=True))/norm
                            result["kick_angle_from_selected_target_deg"] = math.degrees(math.acos(min(1,max(-1,cosine))))
            trials.append(result)
    write_json(output/"smoke_audit.json",trials)
    return trials
