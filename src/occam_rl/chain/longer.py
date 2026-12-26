"""Exploratory eight-term arithmetic. See reports/amendment-008-longer-chains.md."""

from .analysis import compare

# Independent pools and eight-term adapters keep the original estimates intact.
SPECS = {"long_train": [68000000, 256, 8], "long_test": [69000000, 512, 8]}
LONG = {"long_occam": "occam", "long_accuracy": "accuracy", "long_steps": "steps"}
ORDER = ("long_occam", "prompt_ordinary", "prompt_concise", "prompt_occam",
         "occam", "accuracy", "steps", "long_accuracy", "long_steps")


def equation_effects(records):
    """Compare complete equation sequences, regardless of tag or submitted answer."""
    if not records:
        return {}
    if "long_occam" not in records or not records.keys() <= set(ORDER):
        raise ValueError("Missing focal policy or unregistered longer-chain policy")
    effects = {}
    for label, rows in records.items():
        if label == "long_occam":
            continue
        result = compare(records["long_occam"], rows, key="equations")
        if label != "prompt_ordinary":
            del result["p"]
        effects[label] = result
    return effects
