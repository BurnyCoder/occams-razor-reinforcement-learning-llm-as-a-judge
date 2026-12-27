"""Summarize measured comparisons without pooling policies, panels or training seeds."""

from ..schema import PROMPT_ARMS


def overview_rows(data):
    """Use one source for the poster, paper and comparison table."""
    earlier = [arm for arm in data["primary"] if arm != "pilot"] + ["steps"]
    longer = data["long_arms"]
    columns = [("test", earlier, "correct"), ("transfer", earlier, "correct"),
               ("sampled", data["draw_arms"], "correct"), ("long_test", longer, "correct"),
               ("long_test", longer, "equations")]
    for arm in dict.fromkeys(earlier + longer):
        run = data["training"].get(arm)
        cost = ("—" if arm in PROMPT_ARMS else "Pending" if run is None
                else f"{run['status']['seconds']/60:.1f}")
        values = [data["names"][arm], cost]
        for split, scheduled, key in columns:
            row = data["panels"][split].get(arm)
            values.append("—" if arm not in scheduled else "Pending" if not row
                          else f"{row[key]}/{row['n']}")
        yield values


def overview(data):
    """Keep the original baseline visible even when the new comparison is more favorable."""
    lines = ["| Policy | Train min | Four | Six | Four, sampled | Eight | Eight, equations |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    lines.extend("| " + " | ".join(row) + " |" for row in overview_rows(data))
    return "\n".join(lines)


def highlights(data):
    """State the exact primary decision before discussing trained comparators."""
    text = []
    pairs = data["comparisons"]["test"]
    base = pairs.get("prompt_ordinary")
    if base:
        rows = data["panels"]["test"]
        n = rows["occam"]["n"]
        if rows["prompt_ordinary"]["correct"] == n:
            text.append(f"On the main four-term test, the unchanged model solved every question. "
                        f"Occam solved {rows['occam']['correct']} of {n}.")
        else:
            text.append(f"On the main four-term test, Occam solved {rows['occam']['correct']}/{n} "
                        f"and unchanged Qwen solved {rows['prompt_ordinary']['correct']}/{n}.")
        decision = ("Improvement is unresolved" if base["p"] >= .05 else
                    "Accuracy increased" if base["difference"] > 0 else "Accuracy decreased")
        text.append(f"{decision} at seed 17 ({base['wins']} wins, {base['losses']} losses, "
                    f"two-sided exact McNemar p = {base['p']:.3g}).")
    else:
        text.append("The primary comparison with the unchanged policy is pending.")
    if "accuracy" in pairs:
        other = pairs["accuracy"]
        gap = other["difference"]
        contrast = (f"scored {abs(100*gap):.2f} percentage points " +
                    ("lower than" if gap > 0 else "higher than")) if gap else "tied"
        text.append(f"Correctness-only training {contrast} Occam on those questions "
                    f"(Holm-adjusted p = {other['adjusted']:.3g}).")
        if gap == 0:
            text.append("A tie cannot establish equivalence.")
        values = [s["accuracy"]["test"] for s in data["sensitivity"].values() if "accuracy" in s]
        if len(values) > 1:
            text.append(f"Occam beat correctness-only training in {sum(v>0 for v in values)} of "
                        f"{len(values)} matched seeds on this panel.")
    return " ".join(text)


def sampled_interpretation(scores, effect):
    """Keep the original single-draw metric and the looser diagnostic side by side."""
    left, right = scores["occam"], scores["prompt_ordinary"]
    low, high = effect["ci"]
    bounds = ("no observed spread" if effect.get("degenerate") else
              f"{low*100:+.2f} to {high*100:+.2f} percentage points")
    summary = f"The paired 95% batch interval against unchanged Qwen was {bounds}. "
    if effect["wins"]:
        summary += (f"On {effect['discordant']['wins_missing']} of {effect['wins']} Occam wins, "
                    "the unchanged model had no valid submission. ")
    else:
        summary += "Occam had no strict wins against that model. "
    if effect["difference"] * (left["last_integer"] - right["last_integer"]) < 0:
        summary += "The direction reverses under the last-integer check. "
    return (summary + f"The final integer matched on {left['last_integer']}/{left['n']} for Occam "
            f"and {right['last_integer']}/{right['n']} for unchanged Qwen. "
            "This loose check can pick up incidental numbers. Omitting the answer tags changes the "
            "strict score even when the arithmetic is the same.")


def sampled_errors(effects):
    """Partition strict disagreements by the losing policy's actual submission."""
    notes = []
    for arm, name in (("accuracy", "correctness-only training"), ("steps", "the deterministic step bonus")):
        pair = effects.get(arm)
        if not pair or "discordant" not in pair:
            continue
        parts = []
        for side, who in (("wins", "the control"), ("losses", "Occam")):
            if pair[side]:
                wrong = pair["discordant"][f"{side}_wrong"]
                parts.append(f"{who} submitted a wrong number in {wrong} of {pair[side]} Occam {side}")
        if parts:
            notes.append(f"Against {name}, " + " and ".join(parts) + ".")
    if notes:
        notes.append("The remaining disagreements involved a missing or invalid submission. "
                     "These comparisons use one training seed.")
    return " ".join(notes)


def follow_up(data):
    """The one-draw and longer studies have different metrics and have no joint test."""
    text = []
    second = data["panels"]["test"].get("occam_29")
    if second and second.get("continued"):
        text.append(f"On four terms, Occam seed 29 solved {second['correct']}/{second['n']}. "
                    f"In {second['continued']} of its {second['n']-second['correct']} failures, "
                    "it wrote every requested equation correctly, continued with at least one extra operation "
                    "and submitted a wrong integer. This post hoc observation leaves all scores unchanged.")
    for split, title in (("sampled", "With one sampled response per fresh four-term question"),
                         ("long_test", "On complete ordered equations for the eight-term follow-up")):
        effects = data["comparisons"][split]
        if "prompt_ordinary" not in effects:
            continue
        prefix = "long_" if split == "long_test" else ""
        names = {"prompt_ordinary":"unchanged", prefix+"accuracy":"correctness only", prefix+"steps":"step bonus"}
        gaps = [f"{100*effects[k]['difference']:+.2f} versus {v}" for k, v in names.items() if k in effects]
        text.append(f"{title}, Occam's differences in percentage points were " + ", ".join(gaps) + ".")
        if split == "sampled" and "discordant" in effects["prompt_ordinary"]:
            text[-1] += " " + sampled_interpretation(data["panels"][split], effects["prompt_ordinary"])
            check = data.get("post_hoc_displayed_total")
            if check and "prompt_ordinary" in check["paired"]:
                pair = check["paired"]["prompt_ordinary"]
                extra = check["added_ids"]
                text.append("Post hoc, accepting the exact equations followed by a separate dollar-delimited "
                            f"correct total also credits {len(extra['prompt_ordinary'])} unchanged-model responses "
                            f"and {len(extra['occam'])} Occam responses. The resulting gap is "
                            f"{100*pair['difference']:+.2f} percentage points. The strict result above is unchanged.")
        if split == "sampled" and (errors := sampled_errors(effects)):
            text.append(errors)
        if split == "long_test":
            d = effects["prompt_ordinary"]
            if d["difference"] <= 0:
                text.append("The predicted equation gain did not appear.")
            elif d["ci"][0] <= 0 or d["p"] >= .05:
                text.append("The estimated equation gain remains uncertain.")
            else:
                text.append("The equation comparison favors the longer-trained policy in this exploratory run.")
    return "\n\n".join(text)


def additional_operations(data):
    """Show the post hoc diagnostic on all available panels, including zero counts."""
    if "occam_29" not in data["panels"]["test"]:
        return ""
    table = ["| Policy | Four | Six | Four, sampled | Eight |", "|---|---:|---:|---:|---:|"]
    for arm, name in data["names"].items():
        counts = [data["panels"][s].get(arm) for s in ("test", "transfer", "sampled", "long_test")]
        if any(counts):
            cells = [f"{r['continued']}/{r['n']-r['correct']}" if r and r["correct"] < r["n"]
                     else "No errors" if r else "—" for r in counts]
            table.append("| " + " | ".join([name, *cells]) + " |")
    return ("### Wrong answers after an extra operation\n\n"
            "Post hoc after inspecting Occam seed 29. Each count gives matches out of strict final-answer "
            "errors. The response starts with the exact reference equations in dollar signs, then immediately "
            "writes at least one more marked binary equation starting at the right total and submits a wrong integer. "
            "The check matches the form of the first extra line. It does not check the extra arithmetic, "
            "count later operations or require the last result to equal the submitted integer. "
            "Alternative renderings may escape this check. Dashes mean no observation. A correct prefix "
            "does not establish the effect of an earlier stop. Compare https://arxiv.org/abs/2606.02835.\n\n"
            + "\n".join(table))


def error_table(data):
    """Partition strict failures only. The eight-term equation endpoint is separate."""
    if "occam_43" not in data["panels"]["test"]:
        return ""
    sections = ["### Which operations did the model write?",
        "Post hoc after inspecting the third Occam seed. Count each strict answer failure once. "
        "Missing includes invalid submissions and exhausted contexts. Extra uses the preceding "
        "additional-operation check. For the next three categories, require one plain or dollar-marked "
        "equation per nonempty line, starting at the first number, carrying each result forward and "
        "ending at the submitted integer. Arithmetic means the model kept the requested operations "
        "and wrote at least one false equality. Omitted and Flipped require every equality to be true "
        "but one signed term after the first to be absent or have its sign reversed. Other includes "
        "mixed errors and unrecognized formats. A locally valid calculation can use the wrong input. "
        "These are observations about text. They cannot identify the cause of the errors. For related "
        "work on inspecting individual steps see https://aclanthology.org/2025.acl-long.50.pdf."]
    keys = ("missing", "continued", "arithmetic", "omitted", "flipped", "other")
    for split, title in (("test", "Four terms"), ("transfer", "Six terms"),
                         ("sampled", "One draw"), ("long_test", "Eight terms")):
        rows = data["panels"][split]
        if not rows:
            continue
        lines = [f"| {title} | Failed | Missing | Extra | Arithmetic | Omitted | Flipped | Other |",
                 "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for arm, row in rows.items():
            counts = [row["failures"].get(k, 0) for k in keys]
            if sum(counts) != row["n"]-row["correct"] or counts[1] != row["continued"]:
                raise ValueError(f"Unreconciled strict failures in {arm} on {split}")
            lines.append("| " + " | ".join([data["names"][arm], str(sum(counts)), *map(str, counts)]) + " |")
        sections.append("\n".join(lines))
    return "\n\n".join(sections)


def reward_audit(data):
    """Explain what the model judge changes beyond rewarding complete ordered work."""
    judged = ["| Occam run | Invalid | Denied | Discounted | Changed groups | Invalid only | Valid only | Both |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    lengths = ["| Training | Verified | Below reference | Paid below | Token count varies | Symbol count varies |",
               "|---|---:|---:|---:|---:|---:|"]
    for arm, run in data["training"].items():
        name, check = data["names"][arm], run["lengths"]
        replay = run.get("step_replay")
        if replay:
            judged.append(f"| {name} | {replay['invalid']} | {replay['denied']} | {replay['discounted']} | "
                          f"{replay['changed']}/{replay['groups']} | {replay['invalid_only']} | "
                          f"{replay['valid_only']} | {replay['mixed']} |")
        lengths.append(f"| {name} | {check['verified']} | {check['shorter']} | {check['paid_shorter']} | "
                       f"{check['varied_tokens']} | {check['varied_symbols']} |")
    if len(judged) == 2:
        return ""
    return "\n\n".join(["### What did the judge change beyond a programmatic step bonus?",
        "Post hoc replay on the same sampled answers. Compare Occam with paying the full bonus for every "
        "correct tagged answer with all required equations. Count samples with invalid judgments, valid "
        "denials or reduced ratings on adequate answers. A changed group has different rewards after "
        "subtracting each rule's group mean. Classify those groups by the source of the reduction. "
        "A uniform reduction cancels, even when it affects every sample. These calculations cannot "
        "predict the responses of a separately trained model.", "\n".join(judged),
        "### Can a length reward distinguish correct calculations?",
        "Verified counts samples with the correct tagged answer and ordered equations. Below reference "
        "counts those with fewer marked mathematical symbols than the fully marked reference equations. "
        "Omitting math delimiters can reduce this count. Paid below counts such cases that earned a bonus. "
        "The last columns count questions with different token or symbol counts among verified samples. "
        "The same length across a group cannot rank its members by that length.", "\n".join(lengths)])
