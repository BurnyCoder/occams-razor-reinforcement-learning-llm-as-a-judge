"""Arithmetic-only treatment and seed identities, separate from the original study."""

from ..rewards import reward
from ..schema import PROMPT_ARMS, TRAINED_ARMS

SEED = 17
SEEDS = (SEED, 29, 43)
REPLICATES = ("occam", "accuracy", "steps")
EXTRA = {"steps": ("steps", SEED), **{
    f"{method}_{seed}": (method, seed) for seed in SEEDS[1:] for method in REPLICATES}}


def assignment(label):
    """Only allow runs specified by the arithmetic amendments."""
    if label in EXTRA:
        return EXTRA[label]
    if label in (*TRAINED_ARMS, *PROMPT_ARMS, "pilot"):
        return ("occam" if label == "pilot" else label), SEED
    raise ValueError(f"Unknown Chain Sum run {label}")


def label_for(method, seed):
    """Map a treatment back to its stable artifact key."""
    label = method if seed == SEED else f"{method}_{seed}"
    if assignment(label) != (method, seed):
        raise ValueError(f"Unregistered treatment {method} at seed {seed}")
    return label


def needs_judge(method):
    """The two exact controls perform only arithmetic verification."""
    return method not in ("accuracy", "steps")


def chain_reward(grade, judgment, method, tokens, symbols, scales, bonus, shuffled=None):
    """The ablation pays one terminal bonus for the whole verified derivation."""
    if grade["proof"] and not grade["correct"]:
        raise ValueError("A failed final answer cannot have verified steps")
    if method == "steps":
        return float(grade["correct"] + bonus * grade["proof"])
    return reward(grade["correct"], judgment, method, tokens, symbols, scales, bonus, shuffled)
