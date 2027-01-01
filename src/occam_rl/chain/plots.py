"""Paired effects and literal outputs from the original held-out arithmetic panel."""

import textwrap


def longer_figure(plt, data, folder):
    """Keep ordered calculations, final answers and joint successes on one scale."""
    rows = data["panels"]["long_test"]
    fig, axes = plt.subplots(1, 3, sharey=True, figsize=(11, 2.2+.49*len(rows)), layout="constrained")
    for ax, key, ci, title in zip(axes, ("equations", "correct", "proof"),
            ("equation_ci", "ci", "proof_ci"), ("Ordered equations", "Tagged answer", "Both")):
        for i, (arm, scores) in enumerate(rows.items()):
            color = "#993c24" if arm == "long_occam" else "#127368"
            lo, hi = scores[ci]
            value = scores[key]/scores["n"]
            ax.hlines(-i, lo*100, hi*100, color=color, lw=2)
            ax.scatter(value*100, -i, color=color, s=28, zorder=3)
            ax.text(min(91, max(9, value*100)), .23-i, f"{value:.1%}", ha="center", color=color, fontsize=9)
        ax.set(title=title, xlim=(0, 100), ylim=(.48-len(rows), .68), xlabel="Accuracy (%)")
        ax.grid(axis="x", alpha=.18)
    axes[0].set_yticks([-i for i in range(len(rows))], [data["names"][a] for a in rows])
    fig.suptitle("Eight-term follow-up  /  same questions  /  95% Wilson intervals")
    path = folder / "chain-equations.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def example_pairs(rows):
    """Keep the first win and loss in question order, or the first tie if all tie."""
    if "prompt_ordinary" not in rows:
        return []
    chosen = {}
    first = None
    for pair in zip(rows["occam"], rows["prompt_ordinary"], strict=True):
        a, b = pair
        if a["task_id"] != b["task_id"]:
            raise ValueError("Mismatched paired example")
        first = first or pair
        direction = a["correct"] - b["correct"]
        if direction:
            chosen.setdefault(direction, pair)
    return list(chosen.values()) if chosen else ([first] if first else [])


def paired_figure(plt, data, folder):
    """Plot paired differences on a common symmetric scale, including zero and all intervals."""
    panels = data["comparisons"]
    arms = list(panels["test"])
    bound = max(1., *(abs(x)*100 for split in ("test", "transfer")
                      for d in panels[split].values() for x in d["ci"]))
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(11, 2.4+.68*len(arms)), layout="constrained")
    for ax, split, title in zip(axes, ("test", "transfer"), ("Four terms", "Six terms · descriptive")):
        ax.axvline(0, color="#727f8a", ls="--", lw=1)
        for i, arm in enumerate(arms):
            d = panels[split][arm]
            lo, hi = (100*x for x in d["ci"])
            gap = 100*d["difference"]
            color = "#127368" if gap > 0 else "#993c24" if gap < 0 else "#394a61"
            ax.hlines(-i, lo, hi, color=color, lw=2)
            ax.scatter(gap, -i, color=color, s=35, zorder=3)
            note = f"{gap:+.1f} pp   ·   {d['wins']} W  /  {d['losses']} L"
            if d["degenerate"]:
                note += "   ·   no spread"
            ax.text(0, .23-i, note, ha="center", color=color, fontsize=9,
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
        ax.set(title=title, xlim=(-bound*1.1, bound*1.1), ylim=(.45-len(arms), .63),
               xlabel="Occam minus comparator (percentage points)")
        ax.grid(axis="x", alpha=.15)
    axes[0].set_yticks([-i for i in range(len(arms))], [data["names"][a] for a in arms])
    title = "Strict accuracy  /  pointwise paired 95% bootstrap intervals  /  Occam wins and losses"
    p = panels["test"].get("prompt_ordinary", {}).get("p")
    if p is not None:
        title += f"\nPrimary comparison with unchanged Qwen · exact McNemar p = {p:.3g}"
    fig.suptitle(title)
    path = folder / "chain-paired.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def examples_figure(plt, data, folder):
    """Show the actual EOS markers and answer tags. Disable TeX parsing for literal dollars."""
    pairs = example_pairs(data["examples"]["test"])
    fig, axes = plt.subplots(len(pairs), 2, squeeze=False, figsize=(11, .8+2.9*len(pairs)),
                             layout="constrained")
    tied = all(a["correct"] == b["correct"] for a, b in pairs)
    subtitle = "First paired item · all strict outcomes tied" if tied else "First disagreement in each observed direction"
    fig.suptitle("Four-term examples  /  " + subtitle, fontsize=14)
    for pair, row_axes in zip(pairs, axes):
        for name, row, ax in zip(("Occam", "Unchanged"), pair, row_axes):
            correct = row["correct"]
            label = "Correct with steps" if row["proof"] else "Correct final" if correct else "Strict failure"
            ax.set_facecolor("#ebf6f1" if correct else "#fff0e8")
            ax.set(xticks=[], yticks=[])
            for spine in ax.spines.values():
                spine.set_visible(False)
            ax.text(.04, .91, f"{name}   /   {label}", weight="bold", fontsize=12, va="top",
                    color="#136751" if correct else "#9d3e2a")
            ax.text(.04, .77, f"{row['question']}     ·     Reference  {row['target']}", va="top", fontsize=11)
            lines = [p for line in row["trace"].splitlines() for p in (textwrap.wrap(line, 54,
                     replace_whitespace=False, drop_whitespace=False) or [""])]
            # Keep long failures in full in JSON and the explorer, and label any excerpt.
            if len(lines) > 7:
                lines = lines[:3] + ["[excerpt · full response in explorer]"] + lines[-3:]
            ax.text(.04, .60, "\n".join(lines), va="top", fontfamily="monospace", fontsize=9.6,
                    linespacing=1.18, parse_math=False, color="#17273c")
    path = folder / "chain-examples.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path
