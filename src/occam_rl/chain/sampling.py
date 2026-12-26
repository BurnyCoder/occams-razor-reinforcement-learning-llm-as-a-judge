"""Separate one-draw accuracy and uncertainty under the training sampler."""

import math
import statistics

ARMS = ("occam", "prompt_ordinary", "accuracy", "steps")
SPEC = [66000000, 2048, 4]
FIRST_SEED = 67000000


def draw_settings(cfg, offset):
    """Keep the original training distribution, with a reproducible seed per batch."""
    if offset < 0 or offset % cfg["eval_batch"] or cfg["eval_batch"] != 8:
        raise ValueError("Unexpected sampling batch")
    return dict(draw_seed=FIRST_SEED + offset // cfg["eval_batch"],
                temperature=cfg["temperature"], top_p=cfg["top_p"], top_k=cfg["top_k"])


def batch_interval(values, size):
    """Use equal batch weights and include question and decoding variation together."""
    if size < 1 or len(values) < 2*size or len(values) % size:
        raise ValueError("Incomplete sampling batches")
    means = [statistics.mean(values[i:i+size]) for i in range(0, len(values), size)]
    effect = statistics.mean(means)
    se = statistics.stdev(means) / math.sqrt(len(means))
    return dict(batches=len(means), se=se, ci=[effect-1.96*se, effect+1.96*se], degenerate=se == 0)


def paired_draws(left, right, size):
    """Compare equal-size clusters with a common seed. See Miller (2024), Eq. 7.

    https://arxiv.org/pdf/2411.00640
    """
    if size < 1 or len({r["task_id"] for r in left}) != len(left):
        raise ValueError("Missing or repeated sampled questions")
    values = []
    for i, (a, b) in enumerate(zip(left, right, strict=True)):
        if (a["task_id"] != b["task_id"] or a["draw_seed"] != b["draw_seed"]
                or a["draw_seed"] != FIRST_SEED + i//size
                or a["correct"] not in (0, 1) or b["correct"] not in (0, 1)):
            raise ValueError("Mismatched sampled pair")
        values.append(a["correct"] - b["correct"])
    interval = batch_interval(values, size)
    return dict(wins=values.count(1), losses=values.count(-1), difference=statistics.mean(values), **interval)
