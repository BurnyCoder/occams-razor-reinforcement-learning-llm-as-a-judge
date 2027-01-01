"""Use the same verified counts for the paper, README, run reports and cards."""

import os
import shutil
from datetime import datetime

from ..io import ROOT, now
from ..readme_assets import replace_block
from ..reporting import build_pdf
from .design import SEEDS, assignment, label_for
from .graphics import matched_figure, share_figures
from .longer import LONG, ORDER
from .overview import additional_operations, error_table, follow_up, highlights, overview, reward_audit
from .plots import paired_figure, examples_figure, longer_figure
from .sampling import ARMS
from .report import ALL_NAMES as NAMES, PRIMARY, RESULTS


def training_table(training):
    """Distinguish a reward contrast from a bonus that changes the ranking of correct work."""
    lines = ["| Training | Correct | Bonus paid | Varying reward | Bonus varies | Among correct | Grad > 0 | Changed tensors |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for arm, r in training.items():
        n = r["status"]["steps"]
        counts = " | ".join(f"{r[k]}/{n}" for k in ("variable", "bonus", "among_correct", "positive"))
        lines.append(f"| {NAMES[arm]} | {r['correct']}/{r['n']} | {r['rewarded']}/{r['n']} | {counts} | "
                     f"{r['status']['changed_parameter_tensors']} |")
    return "\n".join(lines) if training else "No completed Chain Sum training runs yet."


def signal_table(training):
    """Distinguish a changed reward scale from a new preference within a question."""
    header = ["| Groups | All right | Mixed | All failed | No change | Rescaled | Separated | Max rating |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for arm, run in training.items():
        d = run["effects"]
        rating = f"{d['maximal_calls']}/{d['adequate_calls']}" if d["adequate_calls"] else "—"
        header.append(f"| {NAMES[arm]} | {d['all_correct']} | {run['mixed']} | {d['all_failed']} | "
                      f"{d['canceled']} | {d['rescaled']} | {d['separated']} | {rating} |")
    return "\n".join(header)


def trajectory_table(data):
    """Display observable differences without assigning a cause to divergent sampling."""
    if not data["training_pairs"]:
        return ""
    rows = ["| Reference | Comparison | Same text | First different group | Prior credit change | First gradient norms |",
            "|---|---|---:|---:|---:|---:|"]
    for pair in data["training_pairs"]:
        a, b = pair["initial_gradient"]
        rows.append(f"| {NAMES[pair['left']]} | {NAMES[pair['right']]} | {pair['same']}/{pair['n']} | "
                    f"{pair['first_output'] or 'None'} | {pair['first_advantage'] or 'None'} | {a:.4g} / {b:.4g} |")
    return "\n\n".join(["### When did training samples first differ?", "\n".join(rows),
        "Post hoc diagnostic. Rows match initial adapter tensors, seed, questions and sample positions. "
        "Same text counts all identical completions. Group numbers start at one. Prior credit change gives "
        "the first group with different centered rewards among consecutive identical groups at the start. "
        "A constant reward offset cancels. Once any text differs we stop this credit comparison. The first "
        "gradient norms include the reference penalty. Matching the seed does not guarantee identical "
        "updates. An early difference cannot be explained by a later bonus."])


def score_table(data, split):
    """Keep the one-draw batch intervals distinct from the original Wilson intervals."""
    sampled = split == "sampled"
    interval = "95% batch" if sampled else "95% Wilson"
    lines = [f"| Policy | Strict | Accuracy | {interval} | With steps | Submitted | Last integer | Mean tokens |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for arm in (ARMS if sampled else PRIMARY):
        if arm == "pilot":
            continue
        name = NAMES[arm]
        r = data["panels"][split].get(arm)
        if not r:
            lines.append(f"| {name} | Pending | — | — | — | — | — | — |")
            continue
        n = r["n"]
        bounds = "no spread" if r.get("degenerate") else f"{r['ci'][0]:.1%} to {r['ci'][1]:.1%}"
        lines.append(f"| {name} | {r['correct']}/{n} | {r['correct']/n:.1%} | "
                     f"{bounds} | {r['proof']}/{n} | {r['submitted']}/{n} | "
                     f"{r['last_integer']}/{n} | {r['tokens']:.1f} |")
    if not sampled and data["panels"][split]:
        stops = [f"{NAMES[a]} {r['exhausted']}/{r['n']}" for a, r in data["panels"][split].items()
                 if r.get("exhausted")]
        lines += ["", "Context exhaustion across evaluated policies, including additional seeds, "
                  + (", ".join(stops) + ". All others had zero." if stops else "was zero.")]
    return "\n".join(lines)


def contrasts(data, split):
    """Positive values favor Occam. Only the four-term ordinary comparison is primary."""
    sampled = split == "sampled"
    fields = "SE (pp) | Batches" if sampled else "Exact p | Holm p"
    lines = [f"| Comparator | Wins | Losses | Difference (pp) | 95% paired interval (pp) | {fields} |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for arm, r in data["comparisons"][split].items():
        interval = "degenerate" if r["degenerate"] else f"{100*r['ci'][0]:+.1f} to {100*r['ci'][1]:+.1f}"
        adjusted = f"{r['adjusted']:.3g}" if "adjusted" in r else "—"
        tail = f"{100*r['se']:.2f} | {r['batches']}" if sampled else f"{r['p']:.3g} | {adjusted}"
        lines.append(f"| {NAMES[arm]} | {r['wins']} | {r['losses']} | {100*r['difference']:+.1f} | "
                     f"{interval} | {tail} |")
    return "\n".join(lines) if len(lines) > 2 else "No complete pair yet."


def error_breakdown(data, split):
    """Show whether the losing answer was malformed or submitted an incorrect integer."""
    if not data["comparisons"][split]:
        return ""
    n = data["panels"][split]["occam"]["n"]
    lines = ["| Occam seed | Comparator | Same text | Wins | Wrong | Missing | Loose | Losses | Wrong | Missing | Loose |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    groups = {"occam": data["comparisons"][split]}
    for ref, extra in data["extra_pairs"].get(split, {}).items():
        groups[ref] = groups.get(ref, {}) | extra
    for ref, pairs in groups.items():
        seed = assignment(ref)[1]
        for arm, r in pairs.items():
            d = r["discordant"]
            lines.append(f"| {seed} | {NAMES[arm]} | {d['same_text']}/{n} | {r['wins']} | {d['wins_wrong']} | "
                         f"{d['wins_missing']} | {d['wins_loose']} | {r['losses']} | {d['losses_wrong']} | "
                         f"{d['losses_missing']} | {d['losses_loose']} |")
    return "\n".join(lines)


def headline(data):
    """Limit claims to the preregistered endpoint in this one-seed experiment."""
    text = [highlights(data)]
    run = data["training"].get("occam", data["training"].get("pilot"))
    if run:
        status = run["status"]
        label = "pilot" if status["pilot"] else "retained Occam run"
        result = "passed" if status["optimization"] else "failed"
        effect = run["effects"]
        text.append(f"The {label} {result} the optimization check. Of {status['steps']} groups, the extra reward "
                    f"rescaled the correctness signal in {effect['rescaled']} and distinguished correct answers "
                    f"in {effect['separated']}. Scores differed between eligible answers in "
                    f"{run['among_eligible']}/{status['steps']} groups.")
        if run.get("groups"):
            # Compare the logged group mean reward with the mean binary score.
            # A zero spread covers both no bonus and a uniform positive bonus.
            unchanged = [g for g in run["groups"] if g["bonus_spread"] == 0]
            paid = sum(g["reward"] > g["accuracy"] for g in unchanged)
            text.append(f"In {len(unchanged)} groups the bonus left centered rewards unchanged. "
                        f"All samples received the same positive bonus in {paid} groups and none received "
                        f"a bonus in {len(unchanged)-paid}.")
    text.append("The training judge failed qualification. These arithmetic checks cannot establish semantic superiority.")
    return " ".join(text)


def figures(data):
    """Use unsmoothed training points and Wilson intervals on a full probability scale."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    folder = ROOT / "site/figures"
    paths = []
    primary = "occam" if "occam" in data["training"] else "pilot"
    for arm in (primary, "long_occam"):
        if arm not in data["training"]:
            continue
        run = data["training"][arm]
        fig, axes = plt.subplots(2, 2, figsize=(11, 6), layout="constrained")
        for ax, key, title, source in zip(axes.flat, ("accuracy", "reward", "grad_norm", "loss"),
                ("Verified fraction", "Mean reward", "Gradient norm", "Loss"),
                ("groups", "groups", "metrics", "metrics")):
            series = run[source]
            ax.plot([e["step"] + int(source=="groups") for e in series], [e[key] for e in series],
                    color="#147666", marker=".", linewidth=.9)
            ax.set(title=title, xlabel="Update")
            ax.grid(alpha=.2)
            if key != "loss":
                ax.set_ylim(bottom=0, top={"accuracy":1.05, "reward":1.25}.get(key))
        fig.suptitle(f"Chain Sum  /  {NAMES[arm]} training groups  /  seed 17")
        paths.append(folder / ("chain-long-training.png" if arm == "long_occam" else "chain-training.png"))
        fig.savefig(paths[-1], dpi=160)
        plt.close(fig)
    if data["panels"]["test"]:
        fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True, layout="constrained")
        for ax, split, label in zip(axes, ("test", "transfer"), ("Four terms", "Six terms")):
            panel = [(k, r) for k, r in data["panels"][split].items() if k in PRIMARY]
            for i, (arm, r) in enumerate(panel):
                y, p = -i, 100*r["correct"]/r["n"]
                color = "#c05630" if arm == "occam" else "#116754"
                ax.hlines(y, 100*r["ci"][0], 100*r["ci"][1], color=color, lw=2)
                ax.scatter(p, y, color=color, zorder=3)
                ax.text(p, y+.21, f"{p:.1f}%", ha="center", color=color, fontsize=9)
            ax.set(title=label, xlabel="Strict accuracy (%)", xlim=(0, 100))
            ax.grid(axis="x", alpha=.2)
        labels = [NAMES[a] for a in data["panels"]["test"] if a in PRIMARY]
        axes[0].set_yticks([-i for i in range(len(labels))], labels)
        axes[0].set_ylim(.4-len(labels), .65)
        fig.suptitle("Chain Sum  /  exact answers with 95% Wilson intervals")
        paths.append(folder / "chain-accuracy.png")
        fig.savefig(paths[-1], dpi=160)
        plt.close(fig)
    if data["comparisons"]["test"]:
        paths.append(paired_figure(plt, data, folder))
        paths.append(examples_figure(plt, data, folder))
    if data["panels"]["long_test"]:
        paths.append(longer_figure(plt, data, folder))
    if "steps_43" in data["panels"]["test"]:
        paths.append(matched_figure(plt, data, folder))
    if "accuracy" in data["comparisons"]["test"]:
        # The PDF already contains all corresponding tables and intervals.
        share_figures(plt, data, folder)
    return paths


def example(row):
    """Preserve the complete first output even if it is wrong."""
    return f"Input: {row['question']}\n\nReference: {row['target']}\n\n~~~text\n{row['trace']}\n~~~"


def training_examples(training):
    """Show why two correct responses earned different rewards without implying transfer."""
    result = []
    for arm, run in training.items():
        if not run["pair"]:
            continue
        a, b = run["pair"]
        rows = [f"### {NAMES[arm]} · training update {a['step']+1}",
                f"Both answers to `{a['question']}` returned `{a['target']}`. "
                "This is the first pair of correct responses with different rewards in the same group."]
        for row in (a, b):
            verdict = "steps verified" if row["proof"] else "step check failed"
            if row["judged"]:
                verdict += (", invalid judgment" if not row["judgment"] else
                            ", adequate" if row["judgment"]["adequate"] else ", inadequate")
            rows.append(f"Reward {row['reward']:.4g} · {verdict}\n\n~~~text\n{row['trace']}\n~~~")
        result.append("\n\n".join(rows))
    return "\n\n".join(result)


def seed_comparison(data):
    """Each seed gets its own matched controls and a shared frozen comparator."""
    if "steps" not in data["training"]:
        return ""
    table = ["| Seed | Method | Four | With steps | Six | With steps | Gap four | Gap six |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    def show(score, field):
        return f"{score[field]}/{score['n']}" if score else "Pending"
    controls = ("prompt_ordinary", "accuracy", "steps")
    for seed in SEEDS:
        pairs = data["sensitivity"].get(str(seed), {})
        for control in ("occam", *controls):
            label = control if control == "prompt_ordinary" else label_for(control, seed)
            cells = []
            for split in ("test", "transfer"):
                r = data["panels"][split].get(label)
                cells.extend([show(r, "correct"), show(r, "proof")])
            cells.extend(f"{100*pairs[control][s]:+.1f}" if control in pairs else "—"
                         for s in ("test", "transfer"))
            table.append(f"| {seed} | {NAMES[control]} | " + " | ".join(cells) + " |")
    result = ["### Step bonus and seed sensitivity",
              "The step bonus pays the full extra reward for a correct answer with all verified equations. "
              "It skips the judge. Four and Six give strict counts for each question length. With steps "
              "also requires every equation. Gaps are Occam minus the row in percentage points within "
              "that seed. Unchanged is a single shared greedy baseline. All seeds reuse the same test items.",
              "\n".join(table)]
    for control in controls:
        values = [v[control]["test"] for v in data["sensitivity"].values() if control in v]
        if values:
            result.append(f"Against {NAMES[control].lower()}, Occam was strictly higher on four terms in "
                          f"{sum(x > 0 for x in values)}/{len(values)} available seed comparisons. "
                          f"Observed differences ranged from {min(values)*100:+.1f} to {max(values)*100:+.1f} pp.")
    result.append("These are descriptive ranges. Changing the training seed can change both the initial "
                  "adapter and which training expressions are selected. No questions are pooled across seeds.")
    return "\n\n".join(result)


def sampled_results(data):
    """Report one sampled attempt separately from the most likely token policy."""
    scores = data["panels"]["sampled"]
    if not scores:
        return ""
    exhausted = ", ".join(f"{NAMES[a]} {s['exhausted']}/{s['n']}" for a, s in scores.items())
    sections = ["### One sampled answer on fresh four-term questions",
        "Each policy gets one draw using the training sampler on each new question. The paired intervals "
        "use the variation across batches of questions with shared random seeds. SE is the standard error "
        "in percentage points. The greedy and sampled panels use different questions. This descriptive "
        "check cannot isolate the effect of decoding. Context exhaustion counts are " + exhausted + ".",
        score_table(data, "sampled"), contrasts(data, "sampled"), error_breakdown(data, "sampled")]
    if "prompt_ordinary" in scores and "occam" in scores:
        a, b = scores["occam"], scores["prompt_ordinary"]
        valid = a["submitted"] - b["submitted"]
        correct = a["correct"] - b["correct"]
        sections.append(f"Across all {a['n']} sampled items, Occam minus unchanged Qwen gave "
                        f"{valid:+d} valid submissions and {valid-correct:+d} wrong submitted integers. "
                        f"Subtracting the second difference from the first gives {correct:+d} strict successes. "
                        "This identity cannot separate a change in formatting from a change in arithmetic skill.")
    # Keep this diagnostic out of the registered comparisons and the abstract.
    for key, column in (("post_hoc_sampled_equations", "Equations"), ("post_hoc_displayed_total", "Either form")):
        check = data.get(key)
        if not check or not check["paired"]:
            continue
        rows = [f"| Comparator | {column} | Occam only | Comparator only | Gap (pp) | 95% batch interval (pp) |",
                "|---|---:|---:|---:|---:|---:|"]
        counts = check["counts"]
        n = scores["occam"]["n"]
        for arm, pair in check["paired"].items():
            low, high = pair["ci"]
            bounds = "no spread" if pair["degenerate"] else f"{100*low:+.2f} to {100*high:+.2f}"
            rows.append(f"| {NAMES[arm]} | {counts[arm]}/{n} | {pair['wins']} | {pair['losses']} | "
                        f"{100*pair['difference']:+.2f} | {bounds} |")
        if key == "post_hoc_displayed_total":
            sections.extend(["### Post hoc check of answer formatting",
                "After inspecting failures, we kept every strict success and also counted one observed format. "
                "A normally stopped response must otherwise consist only of the exact reference equations "
                "and the correct integer on a separate final line, each line enclosed in dollar signs. "
                "We ignore blank lines and surrounding whitespace. This is narrower than taking the last integer. "
                f"Occam scored {counts['occam']}/{n} under this rule. The table shows each comparator's total "
                "and the paired difference from Occam (Occam minus comparator). These descriptive batch intervals "
                "do not account for choosing this check after inspecting responses. The registered scores stand.",
                "\n".join(rows)])
            continue
        sections.extend(["### Post hoc check of sampled equations",
            f"Occam wrote all expected equations in order and stopped normally on {counts['occam']}/{n} responses. "
            "This check ignores the final answer and its tags. It counts equal signs and matches binary equations, "
            "without judging prose or requiring dollar signs. Gaps subtract the comparator from Occam. "
            "The same batch method gives descriptive intervals for these fixed policies. This additional check "
            "cannot isolate the cause of an error or change the registered strict result.", "\n".join(rows)])
    return "\n\n".join(sections)


def longer_results(data):
    """Report each of the registered eight-term endpoints without pooling lengths."""
    scores = data["panels"]["long_test"]
    if not scores:
        return ""
    result = ["### Eight terms · exploratory calculation check",
              "The unchanged model reached the ceiling on the main test. This follow-up compares the "
              "seven ordered equations even when the final answer is missing or wrong. A correct answer "
              "can also have incorrect working or a different order. Both means the two checks pass "
              "together. All three percentages have 95% Wilson intervals. A label ending in (8 terms) "
              "identifies training on longer chains. The other trained policies used four-term examples."]
    table = ["| Policy | Equations | Tagged answer | Both |", "|---|---:|---:|---:|"]
    diagnostics = ["| Policy | Submitted | Last integer | Mean tokens | Exhausted |", "|---|---:|---:|---:|"]
    for arm in ORDER:
        name, row = data["names"][arm], scores.get(arm)
        if not row:
            table.append(f"| {name} | Pending | — | — |")
            continue
        n = row["n"]
        cells = []
        for key, ci in (("equations", "equation_ci"), ("correct", "ci"), ("proof", "proof_ci")):
            value, (low, high) = row[key], row[ci]
            cells.append(f"{value}/{n} · {value/n:.1%} ({low:.1%} to {high:.1%})")
        table.append(f"| {name} | " + " | ".join(cells) + " |")
        diagnostics.append(f"| {name} | {row['submitted']}/{n} | {row['last_integer']}/{n} | "
                           f"{row['tokens']:.1f} | {row['exhausted']}/{n} |")
    result.extend(["\n".join(table), "\n".join(diagnostics)])
    effects = data["comparisons"]["long_test"]
    if effects:
        result.append("Positive differences favor eight-term Occam on ordered equations. Intervals use paired "
                      "question resampling. The exact test against unchanged ordinary prompting is descriptive.")
        pairs = ["| Comparator | Wins | Losses | Gap (pp) | 95% paired interval (pp) | Exact p |",
                 "|---|---:|---:|---:|---:|---:|"]
        for arm, d in effects.items():
            low, high = d["ci"]
            bounds = "no spread" if d["degenerate"] else f"{100*low:+.1f} to {100*high:+.1f}"
            p = f"{d['p']:.3g}" if "p" in d else "—"
            pairs.append(f"| {data['names'][arm]} | {d['wins']} | {d['losses']} | "
                         f"{100*d['difference']:+.1f} | {bounds} | {p} |")
        result.append("\n".join(pairs))
    return "\n\n".join(result)


def attempt_name(row):
    """Make repeated invocations visible in both timing and utilization tables."""
    name = f"{NAMES[row['arm']]} {row['phase']}"
    if "attempt" in row:
        name += f" #{row['attempt']}"
    return name + (" (interrupted)" if row.get("failed") else "")


def run_progress(cfg, data):
    """Report separate optimization and evaluation counts and measured local costs."""
    from ..io import read_json
    from .data import MANIFEST
    planned = len(NAMES) - len(LONG)
    evaluated = set(data["panels"]["test"]) & set(data["panels"]["transfer"])
    complete = int("pilot" in data["training"]) + len(evaluated)
    remaining = planned - complete
    lines = [f"{complete}/{planned} initial runs complete, {remaining} remaining in that matrix. "
             f"Completed training phases total {len(data['training'])}. "
             f"Policies evaluated on both panels total {len(evaluated)}. "
             "A retained run requires both greedy panels. The pilot has no evaluation. "
             f"Additional sampled evaluations complete {len(data['panels']['sampled'])}/{len(ARMS)}. "
             f"Eight-term training complete {len(set(LONG) & data['training'].keys())}/{len(LONG)}. "
             f"Eight-term evaluations complete {len(data['panels']['long_test'])}/{len(ORDER)}."]
    if data["progress"]["compute"]:
        lines.append(data["progress"]["compute"])
    path = MANIFEST / "budget.json"
    if path.exists():
        budget = read_json(path)
        sec, steps = budget["seconds_per_update"], budget["updates"]
        lines.append(f"The timed pilot averaged {sec:.1f} seconds per update. The frozen budget is {steps} "
                     f"updates for each retained adapter, projecting {steps*sec/60:.1f} training minutes per "
                     "judged arm at that rate. This estimate includes warm-up inside the training loop. "
                     "Judgment counts and compilation can change the timing.")
    if data["resources"]:
        table = ["| Policy and phase | Elapsed minutes | CPU seconds | Peak process MiB | Min free GPU MiB |",
                 "|---|---:|---:|---:|---:|"]
        for r in sorted(data["resources"], key=lambda x:x["started"]):
            if r.get("failed"):
                free = r["minimum_free_mib"] if r["minimum_free_mib"] is not None else "—"
                table.append(f"| {attempt_name(r)} | {r['elapsed_utc']/60:.1f} UTC | — | — | {free} |")
            else:
                table.append(f"| {attempt_name(r)} | {r['seconds']/60:.1f} | {r['cpu_seconds']:.1f} | "
                             f"{r['peak_process_mib']:.0f} | {r['minimum_free_mib']} |")
        lines.extend(["\n".join(table), "Elapsed time includes loading the models within each phase. "
                      "CPU seconds and peak resident memory cover the main process. GPU headroom is a sampled "
                      "device-wide minimum during optimization or evaluation. No rented GPU or hosted inference "
                      "was used. Electricity cost was not measured."])
        if any(r.get("failed") for r in data["resources"]):
            lines.append("Interrupted rows show the UTC span of logged events. CPU time and peak RAM are "
                         "unavailable for those attempts. Completed rows use a monotonic timer. Gaps between "
                         "attempts are excluded. Only saved batches count toward accuracy.")
            for r in data["resources"]:
                if r.get("sampling_error"):
                    lines.append(f"{attempt_name(r)} had a GPU sampling error. The minimum covers available readings only.")
                if r.get("reissued"):
                    lines.append(f"{attempt_name(r)} regenerated {r['reissued']} answers. "
                                 f"Token sequences differed from the previous attempt for {r['changed']}.")
    sampled = [r for r in data["resources"] if r.get("device")]
    if sampled:
        table = ["| Policy and phase | GPU readings / samples | Mean GPU busy | Peak used MiB | Mean W | Max °C | Max gap (s) |",
                 "|---|---:|---:|---:|---:|---:|---:|"]
        for r in sorted(sampled, key=lambda x:x["started"]):
            d = r["device"]
            mean = f"{d['utilization']:.1f}%" if d["utilization_n"] else "—"
            table.append(f"| {attempt_name(r)} | {d['utilization_n']}/{d['n']} | {mean} | "
                         f"{d['peak_used_mib']} | {d['mean_watts']:.1f} | {d['max_c']} | {d['max_gap_seconds']:.1f} |")
        lines.extend(["\n".join(table), "Device readings include other applications. GPU readings count numeric "
                      "utilization values out of all device samples. Driver errors leave utilization missing. "
                      "The other fields retain valid measurements. Each utilization sample covers a short "
                      "driver window. The maximum gap between device samples includes "
                      "the phase boundaries. Memory peaks between samples can be missed. Unobserved phases "
                      "are omitted here. See [NVIDIA's definitions](https://docs.nvidia.com/deploy/nvidia-smi/index.html) "
                      "and [WSL limitations](https://docs.nvidia.com/cuda/wsl-user-guide/)."])
    return "\n\n".join(lines)


def render(cfg, data):
    """Update just the separate study section while preserving historical visualizations."""
    from ..independent import LINK, publish
    finding, evidence = publish(cfg, data)
    review = f"{finding} [Checks and limits]({LINK})"
    training = data["training"]
    base = f"https://github.com/{cfg['github_repo']}/blob/main/"
    from ..record_review import render_review
    render_review()
    review += (" The original checker could accept part of a longer equation. The proposed whole-line "
               "rule also rejects some valid arithmetic in other formats. Keep these scores on their original "
               "rule. A revised reward needs fresh matched training after checking initial policy and reference "
               f"log probabilities. Training remains paused. [Evidence and next steps]({base}reports/reviews/2027-01-01.md)")
    paths = figures(data)
    short = headline(data)
    progress = run_progress(cfg, data)
    extensions = follow_up(data)
    key = ("Counts show correct tagged answers unless labeled equations. Columns give the number of terms. "
           "Each column uses the same questions across policies. Only the sampled column uses stochastic "
           "decoding. Training minutes include optimization and judging inside the training loop. "
           "Dashes mean the phase is outside the schedule. Trained rows use seed 17.")
    summary = overview(data) + "\n\n" + key
    state = data["progress"]
    phase_status = state["status"] + (" " + state["next"] if state.get("paused_at") else "")
    details = [short, extensions, phase_status, summary,
               "### Four terms · held-out questions", score_table(data, "test"),
               contrasts(data, "test"), error_breakdown(data, "test"),
               "### Six terms · length transfer", score_table(data, "transfer"),
               contrasts(data, "transfer"), error_breakdown(data, "transfer"),
               "### Optimization checks", training_table(training)]
    if data["comparisons"]["test"]:
        details.append("Paired answers are a descriptive breakdown. Same text includes all paired outputs, even "
                       "identical errors. Wins are questions only Occam got right. Losses are questions only "
                       "the comparator got right. Wrong means the losing answer submitted an incorrect tagged "
                       "integer. Missing means it lacked a valid submission. Missing answers may also contain "
                       "arithmetic errors. Loose counts losing answers with the correct last integer. It overlaps "
                       "the other error columns and never changes the verdict. The additional seed and step "
                       "comparisons have no significance tests.")
    details.append("Strict requires one correct terminal integer in answer tags. With steps additionally requires every "
                   "running equation. Submitted counts syntactically valid answers. Last integer is a loose diagnostic "
                   "that may include incidental numbers. Positive differences favor Occam. Paired bootstrap intervals "
                   "cover question variation within one generator and seed. The exact test uses discordant pairs. "
                   "Holm adjusts the secondary four-term tests. Six-term comparisons are descriptive. "
                   "When every disagreement favors the same policy, bootstrap resampling cannot produce an "
                   "opposite disagreement. The interval can exclude zero even when the exact McNemar test "
                   "leaves the direction unresolved. The exact test governs the primary decision. "
                   "See https://www.statsmodels.org/stable/generated/statsmodels.stats.contingency_tables.mcnemar.html "
                   "and https://arxiv.org/abs/2411.00640 for paired analysis.")
    details.append("Training counts use sampled completions for correctness and bonus payments. Other counts use groups "
                   "or updates. Among correct counts groups where two correct samples earned different rewards. "
                   "Grad > 0 counts positive gradient norms, including possible KL contributions.")
    if training:
        details.extend(["### What changed the training signal?", signal_table(training),
            "The first three counts classify groups by final correctness. The next three compare the assigned "
            "reward with correctness alone on those same outputs. No change means the bonus vanishes after "
            "subtracting the group mean. Rescaled means it increases the gap between right and wrong without "
            "separating correct answers. Separated means correct answers received different rewards. Max rating "
            "counts adequate judge calls that received the highest score, excluding repeated uses of each call. "
            "The two partitions each sum to the update count. This replay holds responses fixed and cannot predict "
            "the trajectory from retraining."])
    sensitivity = seed_comparison(data)
    sample_check = sampled_results(data)
    if sample_check:
        sample_check += ("\n\nSee the archived counts and paired intervals at " + base +
                         "results/chain/summary.json and the independent reconstruction at " +
                         base + "results/audit/chain.json. The formatting example and original publication are at " +
                         base + "reports/reviews/2026-12-27-followup.md.")
    longer = longer_results(data)
    paths_table = trajectory_table(data)
    audit = reward_audit(data)
    extra = "\n\n".join(part for part in (additional_operations(data), error_table(data)) if part)
    section = "\n\n".join(part for part in [*details, audit, paths_table, sensitivity, sample_check, longer,
                                            extra, "### Independent checks", review, *evidence] if part)
    url = base + "reports/amendment-005-chain-sum.md"
    long_url = base + "reports/amendment-008-longer-chains.md"
    report = ROOT / "reports/experiments/chain"
    report.mkdir(parents=True, exist_ok=True)
    samples = [f"### {NAMES[a]}\n\n{example(rows[0])}" for a, rows in data["examples"]["test"].items()]
    samples.extend(f"### Eight terms · {NAMES[a]}\n\n{example(rows[0])}"
                   for a, rows in data["examples"]["long_test"].items())
    more = []
    for arm, r in training.items():
        s = r["status"]
        note = (f"{NAMES[arm]} completed {s['steps']} updates in {s['seconds']/60:.1f} training minutes. "
                f"Minimum sampled free GPU memory was {s['minimum_free_mib']} MiB. "
                f"{r['exhausted']} responses exhausted context. {r['rejected']}/{r['requests']} judge calls "
                f"were invalid, affecting {r['invalid']}/{r['judged']} eligible candidate samples after "
                "reusing identical judgments within a question." if r["judged"] else
                f"{NAMES[arm]} completed {s['steps']} updates in {s['seconds']/60:.1f} training minutes. "
                f"Minimum sampled free GPU memory was {s['minimum_free_mib']} MiB. No samples were judged.")
        note += (f" Of {r['mixed']} groups with both a success and a strict failure, {r['wrong_vs_right']} "
                 "included a wrong tagged integer alongside a correct one. "
                 f"{r['submitted']}/{r['n']} responses had a valid submission and {r['last_integer']}/{r['n']} "
                 "ended with the right last integer under the loose diagnostic.")
        if r["judged"]:
            note += (f" Eligibility for a bonus differed among correct responses in "
                     f"{r['eligibility']}/{s['steps']} groups. Among eligible responses, "
                     f"the paid scores differed in {r['among_eligible']}/{s['steps']} groups.")
        if arm == "shuffled":
            note += (f" Shuffling changed {r['changed_scores']}/{r['n']} assigned scores across "
                     f"{r['nontrivial_shuffle']}/{s['steps']} groups.")
        more.append(note)
        rows = data["examples"]["long_test" if arm in LONG else "test"].get(arm)
        selected = rows[0] if rows else r["example"]
        kind = "held-out" if rows else "training"
        qualification = "The training judge did not qualify. " if r["judged"] else ""
        card = (f"---\nbase_model: {cfg['policy']}\nlibrary_name: peft\nlicense: apache-2.0\n"
                f"tags:\n- reinforcement-learning\n- lora\n---\n# Chain Sum · {NAMES[arm]}\n\n"
                f"Exploratory seed {s['seed']} adapter. {note} {qualification}"
                f"[Protocol]({long_url if arm in LONG else url}) · [All comparisons]({base}reports/experiments/chain/experiment.md) · "
                f"[Records for this adapter]({base.replace('/blob/', '/tree/')}results/chain/{arm}) · "
                f"[Independent checks and limitations]({base}reports/reviews/2026-12-27-evidence.md)\n\n"
                f"{training_table({arm:r})}\n\n"
                f"**Study-wide limitations.** {review}\n\n")
        if rows and arm not in LONG:
            card += f"Four-term strict accuracy was {sum(e['correct'] for e in rows)}/{len(rows)}.\n\n"
        sampled = data["panels"]["sampled"].get(arm)
        if sampled:
            card += f"With one sampled answer per fresh expression, strict accuracy was {sampled['correct']}/{sampled['n']}.\n\n"
            card += (f"[Post hoc format sensitivity and original scores]({base}reports/reviews/2026-12-27-followup.md). "
                     "Strict accuracy requires a tagged answer. The format check leaves all published grades intact.\n\n")
        eight = data["panels"]["long_test"].get(arm)
        if eight:
            card += (f"On the [eight-term follow-up]({long_url}), {eight['equations']}/{eight['n']} "
                     f"had all ordered equations, {eight['correct']}/{eight['n']} gave the right tagged answer "
                     f"and {eight['proof']}/{eight['n']} passed both checks.\n\n")
        (RESULTS / arm / "card.md").write_text(card + f"## First {kind} example\n\n{example(selected)}\n", encoding="utf-8")
    (report / "experiment.md").write_text("# Chain Sum\n\n" + section + "\n\n" + "\n\n".join(more) +
        "\n\n### Run progress and resources\n\n" + progress +
        f"\n\n[Protocol]({url}) · [Raw records](../../../results/chain)\n\n## First held-out example per arm\n\n"
        + ("\n\n".join(samples) or "Pending evaluation.") + "\n", encoding="utf-8")
    (report / "learnings.md").write_text("# What the experiment shows\n\n" + short + "\n\n" + review +
        "\n\n[Group counts and examples](experiment.md) · "
        "[Interpretation](../../reviews/2026-12-26-chain-signal.md) · "
        "[Design and limitations](../../reviews/2026-12-26-chain-design.md)\n\n"
        + "\n\n".join(part for part in (extensions, audit, paths_table, extra, training_examples(training)) if part)
        + "\n", encoding="utf-8")
    update = " ".join(part for part in (state["last"], state["next"]) if part)
    front = f"**Chain Sum progress** · {state['status']}\n\n{state['stages']}\n\n{update}"
    replace_block(ROOT / "README.md", "<!-- PHASES:START -->", "<!-- PHASES:END -->",
                  front + "\n\n[Timings and hardware](reports/progress.md#generated-results) · "
                  "[Run matrix](reports/runs.md) · [Latest results](#can-the-model-learn-to-show-its-arithmetic)"
                  + (" · [Saved checkpoint](reports/resume.md#chain-sum)" if state.get("paused_at") else ""))
    compact = "\n\n".join(part for part in (short, extensions, review) if part)
    if "steps_43" in data["panels"]["test"]:
        compact += ("\n\n![Occam scores and differences from the unchanged, correctness-only and step-only "
                    "baselines by seed and question panel](site/figures/chain-matched.png)")
    if "accuracy" in data["comparisons"]["test"]:
        compact += ("\n\n![First-seed arithmetic scores against unchanged and correctness-only Qwen, "
                    "with paired differences and group reward variation](site/figures/chain-summary.png)")
    compact += "\n\n" + summary
    compact += "\n\n### Four-term accuracy and uncertainty\n\n" + score_table(data, "test")
    if data["comparisons"]["test"]:
        compact += ("\n\n**Four-term paired comparison.** A win means only Occam got the question right. "
                    "Positive gaps favor Occam. The unchanged model is the primary comparison. "
            "[Holm](https://www.jstor.org/stable/4615733) adjusts the secondary tests. "
            "The [exact test](https://www.statsmodels.org/stable/generated/statsmodels.stats.contingency_tables.mcnemar.html) governs the primary decision. "
                    "When all observed disagreements favor one side, a paired bootstrap cannot sample a "
                    "disagreement in the other direction. Its interval can therefore exclude zero even "
                    "when the exact test is inconclusive.\n\n" + contrasts(data, "test"))
    if sensitivity:
        compact += "\n\n" + sensitivity
    if sample_check:
        compact += "\n\n" + sample_check + "\n\n" + evidence[2]
    if longer:
        compact += "\n\n" + longer
    for path in reversed(paths):
        if path.name != "chain-matched.png":
            compact += f"\n\n![Chain Sum {path.stem.split('-')[-1]}](site/figures/{path.name})"
    if "accuracy" in data["comparisons"]["test"]:
        compact += ("\n\n![Chain Sum poster showing the reward mechanism and all first-seed "
                    "comparisons](site/figures/chain-poster.png)")
    compact += ("\n\n[All paired results and examples](reports/experiments/chain/experiment.md) · "
                "[What earned a bonus](reports/experiments/chain/learnings.md) · [Raw records](results/chain)")
    replace_block(ROOT / "README.md", "<!-- CHAIN:START -->", "<!-- CHAIN:END -->", compact)
    for name in ("summary", "experiments", "progress", "runs"):
        replace_block(ROOT / f"reports/{name}.md", "<!-- CHAIN:START -->", "<!-- CHAIN:END -->",
                      "### Chain Sum\n\n" + "\n\n".join(part for part in
                      (front, short, extensions, review, summary, training_table(training)) if part) + "\n\n"
                      + "\n\n".join(more) + "\n\n" + progress +
                      "\n\n[Paired comparisons](experiments/chain/experiment.md)")
    paper = ROOT / "paper/paper.md"
    text = paper.read_text(encoding="utf-8")
    before = text.split("\n## Chain Sum follow-up")[0].split("\n## Claims, implications")[0]
    after = text.split("\n## Claims, implications", 1)[1]
    method = ("## Chain Sum follow-up\n\nThis exploratory experiment uses Reasoning Gym expressions with two-digit "
              "operands, explicit equations and exact answer checks. Qwen3.5-0.8B uses non-thinking mode. "
              "Each panel compares policies on the same held-out items. The main test chooses the most likely token "
              "at each step. A separate panel samples one answer per question. The Occam bonus requires correct steps and a positive adequacy "
              "verdict. The frozen training judge remains unqualified. These scores are separate from H1–H3. "
              "Source and design details appear at https://arxiv.org/abs/2505.24760 and " + url +
              " with additional controls at " + base + "reports/amendment-006-step-control.md and the "
              "separate sampling protocol at " + base + "reports/amendment-007-sampled-accuracy.md. "
              "An independent reconstruction used the saved answers [24]. The equation-only calculation "
              "for the sampled panel was added after examining results. "
              "Following a ceiling on the primary panel, we registered an exploratory eight-term "
              "comparison of ordered equations independently of the final answer at " + long_url)
    # Keep the abstract and the originally pending semantic table separate.
    before = before.replace("### Policy comparisons", "### Original three-domain policy comparisons")
    intro = "\n## Context, motivation, and introduction"
    if intro in before:
        abstract, body = before.split(intro, 1)
        abstract = abstract.split("\n\nSeparate arithmetic experiment.")[0].rstrip()
        before = abstract + "\n\nSeparate arithmetic experiment. " + short + "\n" + intro + body
    content = (before + "\n" + method + "\n\n" + section + "\n\n" + data["progress"]["compute"] +
               "\n\n" + "\n\n".join(more)
               + "\n\n## Claims, implications" + after)
    content = content.replace("Libor “Burny” Burian\n", "Libor “Burny” Burian · Hypercurious Lab · burian.lib@gmail.com\n", 1)
    lines = content.splitlines()
    # Keep rebuilds stable for a given evidence snapshot. ReportLab honors the
    # reproducible build convention at https://reproducible-builds.org/specs/source-date-epoch/
    stamp = state.get("paused_at") or max((r["finished"] for r in data["resources"]), default=now())
    stamp = max("2027-01-01T00:00:00+00:00", stamp)
    lines[4] = stamp[:10] + ". Living research report with preserved preregistration and dated amendments."
    content = "\n".join(lines) + "\n"
    paper.write_text(content, encoding="utf-8")
    original = [ROOT / "site/figures" / name for name in ("architecture.png", "occam-seed17-pilot.png", "judge-comparison.png")]
    inherited = "SOURCE_DATE_EPOCH" in os.environ
    os.environ.setdefault("SOURCE_DATE_EPOCH", str(int(datetime.fromisoformat(stamp).timestamp())))
    try:
        build_pdf(content, original + paths)
    finally:
        if not inherited:
            os.environ.pop("SOURCE_DATE_EPOCH")
    shutil.copyfile(ROOT / "output/pdf/paper.pdf", ROOT / "reports/paper.pdf")
