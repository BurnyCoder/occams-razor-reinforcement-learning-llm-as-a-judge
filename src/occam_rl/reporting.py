"""Regenerate measured tables, plots, paper, and site data from immutable run artifacts.

ReportLab authoring reference: https://docs.reportlab.com/reportlab/userguide/
Missing results remain missing; an empty directory never becomes a zero score.
"""

import json
import math
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from xml.sax.saxutils import escape

from .io import ROOT, now, read_json, read_jsonl, runs_dir, write_json
from .schema import DOMAINS, PROMPT_ARMS, TRAINED_ARMS
from .readiness import collect, write_reports
from .statistics import paired_effect
from .inference import analyze
from .evidence import read_evaluation

START, END = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"


def snapshot() -> dict:
    """A shared data model powers the static explorer and live local dashboard."""
    runs, evaluations, invalid = [], [], []
    frozen_path = ROOT / "manifests/data.json"
    frozen = read_json(frozen_path) if frozen_path.exists() else {}
    for directory in sorted(runs_dir().glob("*")):
        if not directory.is_dir():
            continue
        status = read_json(directory / "status.json") if (directory / "status.json").exists() else {}
        events = read_jsonl(directory / "events.jsonl", tolerate_tail=True)
        rollouts = [r for r in events if r["event"] == "rollout"]
        metrics = [r for r in events if r["event"] == "training_metrics"]
        groups = [r for r in events if r["event"] == "group"]
        if events or status:
            by_step = defaultdict(list)
            for row in rollouts:
                by_step[row["step"]].append(row)
            curve = [{"step": step, "accuracy": statistics.mean(r["correct"] for r in rows),
                      "reward": statistics.mean(r["reward"] for r in rows),
                      "tokens": statistics.mean(r["tokens"] for r in rows)} for step,rows in sorted(by_step.items())]
            runs.append({"name": directory.name, "status": status, "curve": curve, "metrics": metrics,
                         "last_event": events[-1]["time"] if events else None,
                         "training_correct": sum(r["correct"] for r in rollouts),
                         "training_truncated": sum(r["truncated"] for r in rollouts),
                         "unique_tasks": len({r["task_id"] for r in rollouts if "task_id" in r}),
                         "verifier_failure_counts": dict(Counter(r.get("verifier", {}).get("reason", "unrecorded")
                             for r in rollouts if not r["correct"])),
                         "source_events": f"runs/{directory.name}/events.jsonl",
                         "groups": len(groups), "nonzero_reward_groups": sum(r["reward_spread"] > 0 for r in groups),
                         "rollouts": len(rollouts), "training_accuracy": statistics.mean(r["correct"] for r in rollouts) if rollouts else None})
        for path in sorted(directory.glob("eval-*/results.jsonl")):
            manifest, rows, issues = read_evaluation(path,frozen)
            if issues:
                invalid.append({"directory":str(path.parent.relative_to(runs_dir())),"issues":issues})
            for domain in ("all", *DOMAINS):
                if domain == "all" and {r.get("domain") for r in rows} != set(DOMAINS):
                    continue
                selected = rows if domain == "all" else [r for r in rows if r.get("domain") == domain]
                if not selected:
                    continue
                # Equal-domain macro weighting for the overall row.
                groups = [[r for r in selected if r["domain"] == d] for d in DOMAINS] if domain == "all" else [selected]
                groups = [group for group in groups if group]
                record = {"run": directory.name, "split": manifest.get("split","unknown"), "domain": domain,
                          "arm": manifest.get("arm"), "seed": manifest.get("seed"), "n": len(selected),
                          "complete": not issues, "evidence_issues": issues,
                          "exploratory": manifest.get("limit_per_domain") is not None or manifest.get("exploratory_judge_override", False)}
                for key in ("correct", "adequate", "simplicity", "quality", "tokens", "formal_length", "seconds", "truncated"):
                    values = [r.get(key) for group in groups for r in group]
                    record[key] = (statistics.mean(statistics.mean(r[key] for r in group) for group in groups)
                                   if all(isinstance(v, (int, float)) and math.isfinite(v) for v in values) else None)
                evaluations.append(record)
    return {"generated_at": now(), "runs": runs, "evaluations": evaluations, "invalid_evaluations":invalid, "readiness": collect()}


def comparisons(cfg: dict) -> dict:
    """Keep the original reporting entry point and expose all registered contrasts."""
    return analyze(cfg, ROOT, runs_dir(), paired_effect)


def score_table(rows: list[dict], pending_arms=None) -> str:
    """All displayed measured numbers are formatted here from result records."""
    header = "| Run | Split | N | Accuracy | Adequacy | C × A × S | Tokens | Status |\n|---|---|---:|---:|---:|---:|---:|---|"
    lines = []
    overall = {(r["run"], r["split"]) for r in rows if r["domain"] == "all"}
    for row in rows:
        if row["domain"] != "all" and (row["run"], row["split"]) in overall:
            continue
        status = ("complete" if row["complete"] else "partial / unverified") + ("; exploratory" if row["exploratory"] else "")
        values = [f"{row[k]:.{digits}f}" if row[k] is not None else "—"
                  for k, digits in (("correct", 3), ("adequate", 3), ("quality", 3), ("tokens", 1))]
        split = row["split"] + (" / " + row["domain"] if row["domain"] != "all" else "")
        lines.append(f"| {row['run']} | {split} | {row['n']} | " + " | ".join(values) + f" | {status} |")
    if not lines:
        lines = [f"| {arm} | pending | — | — | — | — | — | not evaluated |"
                 for arm in ((*TRAINED_ARMS, *PROMPT_ARMS) if pending_arms is None else pending_arms)]
    return header + "\n" + "\n".join(lines)


def training_table(runs: list[dict]) -> str:
    """Expose failed learning signals without treating training samples as evaluations."""
    lines = []
    for run in runs:
        if not run["rollouts"]:
            continue
        status = run["status"]
        steps = status.get("steps", max((r["step"] for r in run["metrics"]), default=0))
        state = "in progress" if not status else "interrupted"
        if status.get("complete"):
            state = "complete pilot" if status.get("pilot") else "complete"
        changed = status.get("changed_parameter_tensors", "—")
        lines.append(f"| {run['name']} | {steps} | {run['training_correct']} / {run['rollouts']} | "
                     f"{run['training_truncated']} | {run['nonzero_reward_groups']} / {run['groups']} | {changed} | {state} |")
    if not lines:
        return "No training rollout group has completed."
    return ("| Run | Updates | Correct / traces | Truncated | Groups with reward spread | Changed tensors | State |\n"
            "|---|---:|---:|---:|---:|---:|---|\n" + "\n".join(lines))


def training_details(runs: list[dict]) -> str:
    """Show sample dependence and failure reasons without reclassifying raw outcomes."""
    parts = []
    for run in runs:
        if not run["rollouts"]:
            continue
        source = "https://huggingface.co/datasets/BurnyCoder/occam-rl-artifacts/blob/main/" + run["source_events"]
        parts.append(f"{run['name']}: {run['rollouts']} recorded rollouts across {run['unique_tasks']} distinct tasks. "
                     f"Repeated rollouts are not independent tasks. Source: {source}")
        parts.append("| Verifier rejection reason | Recorded traces |\n|---|---:|\n" + "\n".join(
            f"| {reason} | {count} |" for reason, count in sorted(run["verifier_failure_counts"].items())))
    return "\n\n".join(parts)


def model_card(cfg: dict, run: dict, evaluations: list[dict], audit_text: str = "") -> str:
    """Use the same measured tables for the local card and the Hub publication."""
    status, name = run["status"], run["name"]
    text = f"""---
license: apache-2.0
base_model: {cfg['policy']}
library_name: peft
tags:
- reinforcement-learning
- grpo
- lora
---
# {name}

The [January review](https://github.com/BurnyCoder/occams-razor-reinforcement-learning-llm-as-a-judge/blob/main/reports/reviews/2027-01-01.md) documents split conflicts and prospective changes to numeric scoring. Training is paused. Preserve the original scorer with this pilot.

Research author: Libor “Burny” Burian. This LoRA artifact has no demonstrated advantage over the base model or baselines.

Pilot: {status.get('pilot')}. Training judge qualified: {status.get('judge_qualified')}.
Training-only judge waiver: {status.get('exploratory_judge_override')}.
Completion denotes finished scheduled updates, not successful learning. Parameter changes below are the recorded runtime comparison, not an independent reconstruction of the initial tensors.

## Training evidence

"""
    text += training_table([run]) + "\n\n" + training_details([run])
    text += "\n\n## Held-out evaluation\n\n" + score_table(evaluations, pending_arms=[name])
    text += f"\n\nCode, limitations, data rights, and the independent fact-check: https://github.com/{cfg['github_repo']}/blob/main/reports/independent-fact-check.md\n"
    text += "\nThe base model and project code are Apache-2.0; dataset records retain their separate source licenses. Checkpoint files are available under training-state; successful interrupted-training resumption has not been demonstrated.\n"
    result = ROOT / "results/scientific-audit.json"
    if not audit_text and result.is_file():
        from .study_audit import audit_summary
        audit_text = audit_summary(read_json(result))
    if audit_text:
        text += (f"\n{audit_text} [Public task conflicts and scoring holds]"
                 f"(https://github.com/{cfg['github_repo']}/blob/main/reports/reviews/2026-12-29-review.md) · "
                 "[Current evidence and original results]"
                 f"(https://github.com/{cfg['github_repo']}/blob/main/reports/reviews/2026-12-27-evidence.md)\n")
    return text


def figures(cfg: dict, data: dict) -> list[Path]:
    """Use zero-based accuracy axes; never synthesize points or silently smooth curves."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .readme_assets import architecture
    target = ROOT / "site/figures"
    target.mkdir(parents=True, exist_ok=True)
    # Paper-style system diagram; components no recorded run has exercised are drawn dashed.
    paths = [architecture(cfg, data, target / "architecture.png")]
    for run in data["runs"]:
        if not run["curve"]:
            continue
        fig, axes = plt.subplots(2, 2, figsize=(10, 6))
        for ax,key,label in zip(axes.flat, ("accuracy", "reward", "tokens"), ("Training rollout accuracy", "Training reward", "Generated tokens")):
            ax.plot([r["step"] for r in run["curve"]], [r[key] for r in run["curve"]], marker=".")
            ax.set(xlabel="Completed updates before rollout", ylabel=label)
            ax.set_ylim(bottom=0, top=1 if key == "accuracy" else None)
            ax.grid(alpha=.2)
        loss = [r for r in run["metrics"] if "loss" in r]
        axes[1,1].plot([r["step"] for r in loss], [r["loss"] for r in loss], marker=".")
        axes[1,1].set(xlabel="Completed optimizer updates", ylabel="Optimization loss")
        axes[1,1].grid(alpha=.2)
        fig.suptitle(run["name"] + " — individual rollout groups, no held-out claim")
        fig.tight_layout()
        path = target / f"{run['name']}.png"
        fig.savefig(path, dpi=160)
        plt.close(fig)
        paths.append(path)
    return paths


def examples() -> list[dict]:
    """Select by lexical task ID, not favorable scores; retain complete traces."""
    records = []
    manifest = ROOT / "manifests/data.json"
    frozen = read_json(manifest) if manifest.is_file() else {}
    for path in sorted(runs_dir().glob("*-seed*/eval-*/results.jsonl")):
        _, rows, issues = read_evaluation(path,frozen)
        if issues:
            continue
        rows = sorted(rows,key=lambda r:r["task_id"])
        for domain in DOMAINS:
            records.extend(r for r in [x for x in rows if x["domain"] == domain][:3])
    return records


def build_pdf(markdown: str, paths: list[Path]) -> None:
    """Render a portable paper with readable paragraphs/tables and linked references."""
    from reportlab.lib import colors
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib.units import inch
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle, KeepTogether

    styles = getSampleStyleSheet()
    styles["BodyText"].fontSize, styles["BodyText"].leading = 9, 13
    styles["Title"].fontSize = 20
    story, table_rows = [], []

    def link_url(match):
        """Keep sentence punctuation outside PDF links; retain balanced URL parentheses."""
        if match[1]:
            return f'<link href="{match[2]}" color="#245f49">{match[1]}</link>'
        original = match[0]
        url = original.rstrip(".,;")
        while url.endswith(")") and url.count(")") > url.count("("):
            url = url[:-1]
        return f'<link href="{url}" color="#245f49">{url}</link>' + original[len(url):]

    def linked(text):
        """Format escaped text using https://docs.reportlab.com/reportlab/userguide/ch6_paragraphs/."""
        text = re.sub(r"\[([^\]]+)\]\((https?://[^\s)]+)\)|https?://[^\s<]+", link_url, text)
        text = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", text)
        return re.sub(r"`([^`]+)`", r'<font name="Courier" size="8">\1</font>', text)

    def flush_table():
        if table_rows:
            # ReportLab includes cell padding within each width. Match both heading and
            # column count so the long sampled fractions have room in every panel.
            # https://docs.reportlab.com/reportlab/userguide/ch7_tables/
            heading, columns = table_rows[0][0].strip(), len(table_rows[0])
            widths = {"Policy": {4: [96, 139, 139, 139],
                                 5: [115, 93, 90, 106, 90],
                                 7: [108, 57, 59, 53, 80, 57, 95],
                                 8: [76, 60, 55, 83, 60, 60, 60, 55]}.get(columns),
                      "Training": [75, 58, 60, 58, 58, 57, 55, 66],
                      "Groups": [92, 56, 48, 56, 64, 62, 70, 65],
                      "Occam seed": [45, 80, 59, 36, 42, 44, 38, 41, 42, 44, 38],
                      "Seed": [42, 87, 60, 60, 60, 60, 57, 57],
                      "Comparator": ([90, 72, 69, 92, 64, 116] if columns == 6 and table_rows[0][1].strip() in {"Equations", "Either form"} else
                                     [111, 50, 55, 75, 130, 62] if columns == 6 else
                                     [82, 44, 44, 76, 100, 58, 58])}.get(heading)
            if len(table_rows[0]) == 8 and table_rows[0][1].strip() == "Failed":
                widths = [120, 47, 53, 42, 63, 53, 51, 45]
            if widths is None and len(table_rows[0]) == 8:
                widths = [110, 55, 30, 55, 55, 60, 55, 65]
            if heading == "Policy" and table_rows[0][1].strip() == "Original":
                widths = [77, 52, 50, 56, 57, 110, 110]
            table = Table([[Paragraph(linked(escape(cell.strip()).replace("—", "-")), styles["BodyText"])
                            for cell in row] for row in table_rows], repeatRows=1, colWidths=widths)
            table.setStyle(TableStyle([("BACKGROUND", (0,0), (-1,0), colors.HexColor("#e5eee8")),
                                      ("VALIGN", (0,0), (-1,-1), "TOP"), ("GRID", (0,0), (-1,-1), .3, colors.lightgrey)]))
            story.extend([table, Spacer(1, 10)])
            table_rows.clear()
    main_text, _, ai_statement = markdown.partition("\n## AI statement\n")
    for line in main_text.splitlines():
        if line.startswith("|"):
            if not set(line.replace("|", "").replace(" ", "")) <= set("-:"):
                table_rows.append(line.strip("|").split("|"))
            continue
        flush_table()
        if not line.strip():
            continue
        style = "Title" if line.startswith("# ") else "Heading2" if line.startswith("## ") else "Heading3" if line.startswith("### ") else "BodyText"
        text = escape(line.lstrip("# ")).replace("“", '"').replace("”", '"').replace("’", "'").replace("—", " - ").replace("×", " x ")
        text = linked(text)
        # Carry a heading through its following spacer so its table/text stays attached.
        gap = Spacer(1, 5)
        gap.keepWithNext = style.startswith("Heading") or style == "Title"
        paragraph = Paragraph(text, styles[style])
        paragraph.keepWithNext = gap.keepWithNext
        story.extend([paragraph, gap])
    flush_table()
    for path in paths:
        from reportlab.lib.utils import ImageReader
        width, height = ImageReader(str(path)).getSize()
        story.append(Image(str(path), width=6.3*inch, height=6.3*inch*height/width))
    if ai_statement:
        story.append(KeepTogether([Spacer(1, 12), Paragraph("AI statement", styles["Heading2"]),
                                   Paragraph(linked(escape(ai_statement.strip())), styles["BodyText"])]))
    destination = ROOT / "output/pdf/paper.pdf"
    destination.parent.mkdir(parents=True, exist_ok=True)
    def footer(canvas, document):
        """Keep page identity visible when the living report is printed or excerpted."""
        canvas.saveState()
        canvas.setFont("Helvetica", 8)
        canvas.drawString(.6*inch, .3*inch, "Adequate Simplicity under Local GRPO")
        canvas.drawRightString(7.9*inch, .3*inch, str(document.page))
        canvas.restoreState()
    SimpleDocTemplate(str(destination), pagesize=(8.5*inch, 11*inch), rightMargin=.6*inch,
                      leftMargin=.6*inch, topMargin=.6*inch, bottomMargin=.6*inch,
                      title="Adequate Simplicity under Local GRPO", author='Libor "Burny" Burian').build(story, onFirstPage=footer, onLaterPages=footer)


def report(cfg: dict, log) -> None:
    """One command regenerates measured artifacts; publish outputs before the next run."""
    data = snapshot()
    readiness_table = write_reports(data["readiness"])
    data["analysis"] = comparisons(cfg)
    from .study_audit import audit_summary, calculate, write_audit
    audited = calculate(data["analysis"])
    write_audit(audited)
    audit_text = audit_summary(audited)
    data["scientific_audit"] = {"summary": audit_text, "counts": audited["counts"]}
    data["examples"] = examples()
    write_json(ROOT / "site/data.json", data)
    write_json(ROOT / "results/summary.json", data)
    table = score_table(data["evaluations"])
    training = training_table(data["runs"]) + "\n\n" + training_details(data["runs"])
    # These reports also contain a separate, independently dated arithmetic section.
    original = ("\n\n[Current arithmetic results](#chain-sum) · [Run progress and resources](progress.md#generated-results)"
                "\n\n## Original three-domain study\n\n")
    summary = "# Experiment summary" + original + "Generated from run artifacts at " + data["generated_at"] + ".\n\n" + table
    summary += "\n\n## Training diagnostics\n\n" + training + "\n"
    summary += "\n\nAccuracy is the fraction verified correct. Adequacy asks whether necessary reasoning is present. Simplicity summarizes four judge dimensions. C × A × S is zero for wrong or inadequate solutions. Training rollout accuracy is not held-out accuracy.\n"
    summary += "\nPrimary analysis status: `" + data["analysis"]["status"] + "`. See results/summary.json for paired intervals, multiplicity adjustments, and seed sensitivity when available.\n"
    summary += "\n" + audit_text + " [Current checks and original results](reviews/2026-12-27-evidence.md)\n"
    summary += "\n## Prerequisite audits\n\n" + readiness_table + "\n\nSee [readiness evidence](readiness.md) for data counts and individual audit reports.\n"
    (ROOT / "reports/experiments.md").write_text(summary, encoding="utf-8")
    (ROOT / "reports/summary.md").write_text("# Scientific findings" + original + audit_text + "\n\n" + training +
        "\n\n[Correction record and original results](reviews/2026-12-27-evidence.md) · "
        "[Methods, scoring defects and qualification replay](reviews/current-scoring.md)\n", encoding="utf-8")
    for run in data["runs"]:
        notes_url = "https://huggingface.co/datasets/BurnyCoder/occam-rl-artifacts/blob/main/runs/" + run["name"] + "/notes.md"
        text = f"# {run['name']}\n\n" + json.dumps(run["status"], indent=2)
        text += f"\n\n[Original dated investigator notes]({notes_url}) are preserved as historical interpretation. The current evidence and corrections are in [the independent fact-check](independent-fact-check.md)."
        text += "\n\nVerification failures include missing or unparsable submissions; they do not demonstrate that every intermediate mathematical statement is wrong. Parameter changes are the recorded runtime comparison; initial tensors were not separately persisted for reconstruction."
        if run["rollouts"] and not run["training_correct"]:
            text += " No trace passed the correctness gate, so reward judging was not exercised on an eligible trace. The causal explanation remains untested."
        text += "\n\n## Training diagnostics\n\n" + training_table([run]) + "\n\n" + training_details([run])
        text += "\n\n" + score_table([r for r in data["evaluations"] if r["run"] == run["name"]])
        (ROOT / "reports" / f"experiment-{run['name']}.md").write_text(text, encoding="utf-8")
        if run["status"]:
            card_path = ROOT / "docs/model-cards" / f"{run['name']}.md"
            card_path.parent.mkdir(parents=True, exist_ok=True)
            card_path.write_text(model_card(cfg, run, [r for r in data["evaluations"] if r["run"] == run["name"]], audit_text), encoding="utf-8")
    # Figures first: the README block and poster embed the architecture and per-run plots.
    paths = figures(cfg, data)
    from . import readme_assets
    block = readme_assets.build(cfg, data, audited, training, table)
    readme_assets.replace_block(ROOT / "README.md", START, END, block)
    paths.append(ROOT / "site/figures/judge-comparison.png")
    paper = (ROOT / "paper/template.md").read_text(encoding="utf-8").replace("{{RESULTS}}", table)
    paper = paper.replace("{{ANALYSIS_STATUS}}", data["analysis"]["status"]).replace("{{GENERATED_AT}}", data["generated_at"])
    paper = paper.replace("{{READINESS}}", readiness_table)
    paper = paper.replace("{{SCIENTIFIC_AUDIT}}", audit_text)
    paper = paper.replace("{{TRAINING}}", training)
    paper = paper.replace("{{REPORT_DATE}}", data["generated_at"][:10])
    (ROOT / "paper/paper.md").write_text(paper, encoding="utf-8")
    build_pdf(paper, paths)
    from shutil import copyfile
    copyfile(ROOT / "output/pdf/paper.pdf", ROOT / "reports/paper.pdf")
    from .factcheck import build_factcheck
    build_factcheck(data)
    if (ROOT / "configs/chain.json").exists():
        from .record_checks import reconstruct
        reconstruct()
        from .chain.data import settings
        from .chain.report import report as chain_report
        chain_report(settings())
    log.emit("report_built", evaluations=len(data["evaluations"]), runs=len(data["runs"]), analysis=data["analysis"]["status"])
