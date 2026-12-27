"""Rebuild shareable arithmetic summaries from the same verified rows as the paper."""

from collections import Counter

from .design import SEED, SEEDS, label_for
from .overview import overview_rows

INK, MUTED, PAPER = "#10362F", "#3A5B56", "#F5F4EB"
JADE, RUST, GOLD = "#13796C", "#A33F21", "#F5BE63"
COLORS = ("#CBDAD3", JADE, RUST)


def group_type(group):
    """One block per update in observed order, including all constant bonuses."""
    return 2 if group["correct_spread"] else int(group["bonus_spread"] > 0)


def label(ax, x, y, text, size=22, color=INK, bold=False, align="left", font="DejaVu Sans"):
    """Lay out type in the same units on the screen card and the printed poster."""
    ax.text(x, y, text, ha=align, va="top", fontsize=.72*size, color=color, family=font,
            weight="bold" if bold else "normal", parse_math=False)


def box(ax, x, y, width, height, color):
    """Use exact data coordinates so equal-sized blocks always represent one update."""
    from matplotlib.patches import Rectangle
    ax.add_patch(Rectangle((x, y), width, height, facecolor=color, edgecolor="none"))


def matched_rows(data):
    """Compare only policies with the same training seed on a single panel."""
    for split, name in (("test", "Four terms"), ("transfer", "Six terms"),
                        ("sampled", "Four · one draw"), ("long_test", "Eight · equations")):
        panel = data["panels"][split]
        longer = split == "long_test"
        metric = "equations" if longer else "correct"
        sizes = {r["n"] for r in panel.values()}
        if len(sizes) > 1:
            raise ValueError(f"Different denominators on {split}")
        for seed in SEEDS if split in ("test", "transfer") else [SEED]:
            # The unchanged model is shared across seeds, never across panels.
            keys = ["long_"+arm if longer else label_for(arm, seed) for arm in ("occam", "accuracy", "steps")]
            keys.insert(1, "prompt_ordinary")
            yield name, seed, next(iter(sizes), None), [panel[k][metric] if k in panel else None for k in keys]


def matched_figure(plt, data, folder):
    """Show every point estimate, using the same signed color scale throughout.

    https://matplotlib.org/stable/users/explain/colors/colormaps.html
    https://matplotlib.org/stable/gallery/images_contours_and_fields/image_annotated_heatmap.html
    """
    from matplotlib.colors import LinearSegmentedColormap
    rows = list(matched_rows(data))
    gaps = [abs((values[0]-x)/n) for _, _, n, values in rows for x in values[1:]
            if values[0] is not None and x is not None]
    bound = max(gaps, default=0) or 1
    palette = LinearSegmentedColormap.from_list("paired", ["#ecae94", "#fafaf7", "#7ecdbf"], N=257)
    height = 335 + 80*len(rows)
    fig = plt.figure(figsize=(16, height/100), dpi=100, facecolor=PAPER)
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0,1600), ylim=(height,0))
    ax.set_axis_off()
    box(ax, 0, 0, 1600, 64, INK)
    label(ax, 48, 17, "CHAIN SUM     /     QWEN3.5     /     MATCHED QUESTIONS", 22, "white", True)
    label(ax, 1550, 17, "TRAINING SEEDS", 22, GOLD, True, "right")
    label(ax, 48, 86, "Occam versus three baselines across training seeds", 42, font="DejaVu Serif")
    label(ax, 48, 149, "Each cell shows the baseline score and Occam minus that baseline in percentage points. Positive values favor Occam.", 23, MUTED)
    columns = (48, 371, 565, 843, 1130, 1417)
    for x, name in zip(columns, ("Panel", "Seed", "Occam", "Unchanged", "Correctness only", "Step bonus")):
        label(ax, x, 203, name, 23, bold=True, align="left" if x==48 else "center")
    for i, (name, seed, n, values) in enumerate(rows):
        y = 242 + 80*i
        top = i==0 or rows[i-1][0]!=name
        box(ax, 40, y-3, 1518, 2, MUTED if top else "#d7e0da")
        label(ax, 48, y+21, name, 25, INK, top)
        label(ax, columns[1], y+21, str(seed), 25, MUTED, False, "center")
        for j, score in enumerate(values):
            x = columns[j+2]
            count = "Pending" if score is None else f"{score}/{n}"
            if not j or score is None or values[0] is None:
                label(ax, x, y+21, count, 25, MUTED if score is None else INK, score is not None, "center")
                continue
            gap = (values[0]-score)/n
            box(ax, x-138, y, 276, 74, palette(.5 + .5*gap/bound))
            label(ax, x, y+6, count, 23, INK, False, "center")
            label(ax, x, y+35, f"{100*gap:+.2f} pp" if gap else "Tie", 24, INK, True, "center")
    label(ax, 48, height-78, "Strict tagged answers except for the eight-term row, which checks all seven equations after training on eight terms.", 21, MUTED)
    label(ax, 48, height-45, "Greedy unless marked one draw. Unchanged answers are shared within a panel. Descriptive differences only. See paired intervals in the report.", 20, MUTED)
    path = folder / "chain-matched.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def main_scores(ax, data):
    """Display strict counts before the secondary comparison to prevent cherry-picking."""
    run = data["training"]["occam"]
    seed = run["status"]["seed"]
    box(ax, 0, 0, 1600, 68, INK)
    label(ax, 56, 20, "OCCAM RL     /     REASONING GYM     /     CHAIN SUM", 22, "#ECF5F1", True)
    label(ax, 1544, 20, "HYPERCURIOUS LAB", 22, GOLD, True, "right")
    label(ax, 52, 94, "How did the policies compare?", 60, font="DejaVu Serif")
    label(ax, 56, 180, f"Qwen3.5-0.8B    /    LoRA training seed {seed}    /    Greedy decoding    /    Same held-out questions", 26, MUTED)
    for i, (key, title) in enumerate((("prompt_ordinary", "Unchanged Qwen"),
                                    ("occam", "Occam training"), ("accuracy", "Correctness only"))):
        x = 56+504*i
        fg, bg = ("white", INK) if key == "occam" else (INK, "#E4ECE4")
        box(ax, x, 246, 480, 200, bg)
        label(ax, x+24, 268, title, 26, fg, True)
        four, six = (data["panels"][s][key] for s in ("test", "transfer"))
        label(ax, x+20, 310, f"{four['correct']/four['n']:.1%}", 59, fg, True)
        label(ax, x+453, 335, f"{four['correct']}/{four['n']}", 30, fg, align="right")
        label(ax, x+24, 392, f"Four terms above    ·    Six terms  {six['correct']}/{six['n']}", 21, fg)
    label(ax, 56, 493, "Paired answers on four terms", 30, INK, True)
    label(ax, 56, 549, "Occam vs.", 21, MUTED)
    for x, name in [(348,"Wins"), (455,"Losses"), (579,"Gap"), (743,"p-value")]:
        label(ax, x, 549, name, 21, MUTED, align="right")
    for i, (arm, name) in enumerate((("prompt_ordinary","Unchanged"),("accuracy","Correctness"))):
        result = data["comparisons"]["test"][arm]
        y = 597+55*i
        box(ax, 56, y-12, 687, 2, "#D5DED7")
        label(ax, 56, y, name, 24, bold=True)
        p = result.get("adjusted",result["p"])
        for x, value in zip((348,455,579,743), (result["wins"], result["losses"],
                f"{100*result['difference']:+.1f}", f"{p:.3g}")):
            label(ax, x, y, str(value), 24, align="right", font="DejaVu Sans Mono")
    label(ax, 56, 714, "Gaps in percentage points favor Occam when positive.", 21, MUTED)
    label(ax, 56, 749, "Exact paired tests. Second row uses Holm adjustment.", 21, MUTED)

    label(ax, 808, 493, "Inside Occam training", 30, INK, True)
    groups = [group_type(g) for g in run["groups"]]
    counts = Counter(groups)
    label(ax, 808, 542, f"Centered rewards vs. correctness alone · {len(groups)} groups in update order", 20, MUTED)
    columns = (len(groups)+1)//2
    for i, kind in enumerate(groups):
        dx = 732/columns
        box(ax, 808+dx*(i%columns), 592+(i//columns)*27, dx-3, 23, COLORS[kind])
    for i, name in enumerate(("No change", "Rescaled", "Broke a tie")):
        x = 808+i*240
        box(ax, x, 664, 19, 19, COLORS[i])
        label(ax, x+28, 659, f"{name}  {counts[i]}", 21, bold=True)
    replay = run["step_replay"]
    label(ax, 808, 714, f"Versus a fixed step bonus, credit changed in {replay['changed']} groups.", 21, MUTED)
    label(ax, 808, 749, f"Invalid judgments alone account for {replay['invalid_only']} of those groups.", 21, MUTED)
    box(ax, 0, 814, 1600, 86, INK)
    label(ax, 56, 836, "Exploratory arithmetic only. The training judge failed qualification.", 25, "white", True)
    label(ax, 1544, 838, "Libor “Burny” Burian", 23, GOLD, align="right")


def poster_detail(ax, data):
    """Link the reward mechanism to reproducible measurements on disjoint panels."""
    label(ax, 56, 952, "How the training signal reaches the model", 40, font="DejaVu Serif")
    stages = [
        ("Generate", "Sample four answers", "Show running totals", "Stop on EOS or context"),
        ("Verify", "Check the final tag", "Match every equation", "Reject missing steps for bonus"),
        ("Judge", "Rate verified work", "Require adequacy", "Invalid verdict pays no bonus"),
        ("Update", "Add bonus to correctness", "Subtract group mean", "Dr. GRPO with KL penalty")]
    for i, (title, *lines) in enumerate(stages):
        x = 56+378*i
        box(ax, x, 1030, 354, 188, "#E4ECE4")
        label(ax, x+18, 1050, title, 26, JADE, True)
        for j, text in enumerate(lines):
            label(ax, x+18, 1098+33*j, text, 20)
        if i < len(stages)-1:
            label(ax, x+366, 1106, "→", 24, RUST, True, "center")
    label(ax, 56, 1253, "The solver sees the expression and a worked format example. Ground truth stays with the verifier and training judge.", 22, MUTED)
    label(ax, 56, 1326, "The same questions within each column", 40, font="DejaVu Serif")
    labels = ("Policy", "Train min", "Four", "Six", "Four, sampled", "Eight", "Eight, equations")
    positions = (56, 492, 652, 823, 1093, 1270, 1536)
    for j, (x, title) in enumerate(zip(positions, labels)):
        label(ax, x, 1398, title, 22, MUTED, True, "right" if j else "left")
    for i, row in enumerate(overview_rows(data)):
        y = 1444+i*39
        if not i%2:
            box(ax, 44, y-5, 1510, 37, "#E4ECE4")
        for j, (x, value) in enumerate(zip(positions, row, strict=True)):
            label(ax, x, y, value, 21, MUTED if value in ("—","Pending") else INK,
                  i==0, "right" if j else "left")
    label(ax, 56, 1934, "Counts require correct tagged answers unless labeled equations. The last column checks working in order, independently of tags.", 20, MUTED)
    label(ax, 56, 1970, "Four, sampled uses one draw per fresh question. Eight uses separate items. A dash means the phase was outside the schedule.", 20, MUTED)
    label(ax, 56, 2006, "Length, shuffle and step controls test alternative rewards. Trained rows use the same seed. Further seeds appear in the report.", 20, MUTED)
    box(ax, 0, 2070, 1600, 130, INK)
    label(ax, 56, 2092, "Reasoning Gym   /   Dr. GRPO   /   Qwen3.5   /   Exact arithmetic checks", 24, "white", True)
    label(ax, 56, 2143, "burnycoder.github.io/occams-razor-reinforcement-learning-llm-as-a-judge/#chain", 22, GOLD)


def share_figures(plt, data, folder):
    """Same data and point sizes on a wide summary and a higher-resolution poster."""
    files = []
    for height, name, dpi in ((900, "summary", 100), (2200, "poster", 150)):
        fig = plt.figure(figsize=(16, height/100), dpi=dpi, facecolor=PAPER)
        ax = fig.add_axes((0, 0, 1, 1), xlim=(0,1600), ylim=(height,0))
        ax.set_axis_off()
        main_scores(ax, data)
        if name == "poster":
            poster_detail(ax, data)
        files.append(folder / f"chain-{name}.png")
        fig.savefig(files[-1], dpi=dpi)
        plt.close(fig)
    return files
