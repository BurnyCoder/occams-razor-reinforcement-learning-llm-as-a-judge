"""README assets must be derived from records, select examples without looking at scores, and keep prose intact.

Local context: these tests use small synthetic records shaped like the stored audit and pilot logs.
Global context: `occam report` calls `readme_assets.build`; every number in the README results block must trace to them.
"""

import json

import pytest
from PIL import Image

from occam_rl import readme_assets


def audited_fixture():
    """Two completed judge sets, one interrupted attempt and the length-rule counts used by the audit."""
    complete = dict(complete=True, suite="judge-audit-v3.json", model="Qwen/Qwen3.5-4B", pairs=12, wins=4,
                    omissions=10, rejected=8, invalid=9, outputs=34, pass_gate=False, shorter_preferred=12,
                    dominance_interval=[.14, .61], omission_interval=[.49, .94])
    earlier = complete | dict(suite="judge-audit.json", model="Qwen/Qwen3.5-2B", wins=1, rejected=7, invalid=16,
                              dominance_interval=[.01, .35], omission_interval=[.40, .89])
    interrupted = dict(complete=False, prompts=3, outputs=2)
    pilot = dict(rollouts=2, correct=0, at_cap=2, completion_cap=2048, zero_rewards=2, reward_judgments=0,
                 distinct_tasks=2, optimizer_steps=[1, 2])
    counts = dict(shorter=24, pairs=24, qualified=0, completed=2, canonical_pass=150, mbpp_tasks=150, with_assert=150,
                  with_overlap=149, exact_overlap=146, physics=150, blocked=39)
    return {"qualifications": [earlier, interrupted, complete], "pilot": pilot, "counts": counts,
            "hypotheses": {"H1": {"status": "untested"}}}


def pilot_fixture():
    """Rollouts arrive in log order; the second task sorts first lexically and has two rollouts."""
    prompt = lambda q: {"event": "llm_prompt", "role": "policy", "messages": [{"role": "system", "content": "S"},
                                                                            {"role": "user", "content": q}]}
    rollout = lambda task, domain, trace, reason: {"event": "rollout", "task_id": task, "domain": domain, "step": 0,
        "trace": trace, "correct": 0, "reward": 0.0, "tokens": 2048, "truncated": True,
        "verifier": {"correct": False, "reason": reason, "extracted": ""}}
    events = [prompt("Solve 2x=4."), rollout("proc/train/math/2", "math", "first trace", "Expected exactly one final answer"),
              prompt("Write f."), rollout("mbpp/1", "code", "code trace A", "Expected exactly one code submission"),
              prompt("Write f."), rollout("mbpp/1", "code", "code trace B", "Expected exactly one code submission")]
    tasks = {"proc/train/math/2": {"question": "Solve 2x=4.", "answer": "2", "unit": "", "domain": "math",
                                   "entrypoint": "", "tests": [], "reference": "Divide by 2."},
             "mbpp/1": {"question": "Write f.", "answer": "", "unit": "", "domain": "code", "entrypoint": "f",
                        "tests": ["assert f() == 1"], "reference": "def f():\n    return 1"}}
    return events, tasks


def test_judge_rows_pair_each_completed_set_with_the_length_rule_on_the_same_items():
    """Interrupted attempts have no verdict; each row compares judge and length rule on identical stimuli."""
    rows = readme_assets.judge_comparison_rows(audited_fixture())
    assert [r["suite"] for r in rows] == ["judge-audit.json", "judge-audit-v3.json"]
    assert (rows[1]["wins"], rows[1]["pairs"], rows[1]["shorter"], rows[1]["rejected"], rows[1]["omissions"]) == (4, 12, 12, 8, 10)
    table = readme_assets.judge_comparison_table(rows)
    assert "| judge-audit-v3.json | Qwen/Qwen3.5-4B | 4/12 [0.14, 0.61] | 12/12 [" in table
    assert "8/10 [0.49, 0.94] | not applicable | 9/34 | no |" in table


def test_pilot_examples_select_first_rollout_per_task_by_id_not_score():
    """Lexical task order and first log occurrence fix the selection before any outcome is read."""
    events, tasks = pilot_fixture()
    examples = readme_assets.pilot_examples(events, tasks, cap=2048)
    assert [e["task_id"] for e in examples] == ["mbpp/1", "proc/train/math/2"]
    assert examples[0]["trace"] == "code trace A"
    assert examples[0]["reference"] == "canonical `f` program; 1 assert"
    assert examples[1]["reference"] == "2"
    assert examples[1]["system"] == "S"
    table = readme_assets.examples_table(examples)
    assert "| proc/train/math/2 | math | Solve 2x=4. | 2 | (none extracted) | Expected exactly one final answer | 2048 / 2048 | 0.0 |" in table


def test_pilot_examples_reject_misaligned_prompts():
    """A prompt that does not match the frozen question means the log was paired incorrectly."""
    events, tasks = pilot_fixture()
    events[0]["messages"][-1]["content"] = "different"
    with pytest.raises(ValueError):
        readme_assets.pilot_examples(events, tasks, cap=2048)


def test_examples_document_keeps_complete_traces():
    """The README table is a summary; the generated document carries every byte of each selected trace."""
    events, tasks = pilot_fixture()
    examples = readme_assets.pilot_examples(events, tasks, cap=2048)
    pair = {"id": "audit/pair/0", "question": "Q", "reference": "R", "better": "short", "worse": "long",
            "judgments": {"better": None, "worse": None}, "suite": "judge-audit-v3.json", "model": "M",
            "audit_file": "configs/judge-audit-v3.json", "record": "results/judge-audits/x.json"}
    text = readme_assets.examples_document(examples, pair)
    assert "code trace A" in text and "first trace" in text and "invalid judgment" in text


def test_fence_normalizes_line_endings_and_outlasts_backticks():
    """Source records may use CRLF (some MBPP references do); generated files must be LF-only and fence-safe."""
    assert readme_assets.fence("a\r\nb") == "```text\na\nb\n```"
    assert readme_assets.fence("x ```` y").startswith("`````text\n")


def test_readme_block_replacement_preserves_outside_text(tmp_path):
    """Only the marked block changes, so handwritten README sections survive every regeneration."""
    readme = tmp_path / "README.md"
    readme.write_text("intro\n<!-- RESULTS:START -->old<!-- RESULTS:END -->\noutro\n", encoding="utf-8")
    readme_assets.replace_block(readme, "<!-- RESULTS:START -->", "<!-- RESULTS:END -->", "new")
    assert readme.read_text(encoding="utf-8") == "intro\n<!-- RESULTS:START -->\n\nnew\n\n<!-- RESULTS:END -->\noutro\n"


def test_highlights_format_numbers_from_records():
    """Headline numbers are formatted from audit counts and pilot evidence, not typed by hand."""
    text = readme_assets.highlights(audited_fixture(), {"evaluations": []})
    assert "0/2 completed sets passed" in text and "24/24" in text and "2/2" in text
    # A pass count must never be presented as the number of failed audits.
    amended = audited_fixture()
    amended["counts"].update(qualified=1, completed=3)
    assert "1/3 completed sets passed" in readme_assets.highlights(amended, {})
    assert "No trained or prompted method has a held-out comparison" in text


def test_figures_are_written_and_gif_is_animated(tmp_path):
    """The social card, poster, comparison chart and pilot animation exist and open."""
    events, tasks = pilot_fixture()
    examples = readme_assets.pilot_examples(events, tasks, cap=2048)
    rollouts = [e for e in events if e["event"] == "rollout"]
    cfg = {"policy": "P", "judge": "J", "gemma_primary": "G", "bonus": .2, "max_completion_tokens": 2048,
           "github_repo": "o/r", "group_size": 2}
    architecture = tmp_path / "architecture.png"
    Image.new("RGB", (40, 20), "white").save(architecture)
    pilot = tmp_path / "pilot.png"
    Image.new("RGB", (40, 20), "white").save(pilot)
    paths = readme_assets.figures(cfg, audited_fixture(), rollouts, examples, tmp_path, architecture, pilot)
    for name in ("judge-comparison.png", "x-summary.png", "poster.png"):
        with Image.open(paths[name]) as image:
            assert image.size[0] > 100
    with Image.open(paths["pilot-rollouts.gif"]) as gif:
        assert gif.n_frames == len(rollouts) + 1
    assert json.dumps(sorted(paths))
