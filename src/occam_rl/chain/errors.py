"""Descriptive patterns in failed submissions, applied only after frozen scoring.

Zheng et al. discuss the ambiguity of steps following an earlier error
(https://aclanthology.org/2025.acl-long.50.pdf, section 3.1). Here we can
check each displayed equality locally and the full operation list separately.
"""

import re
from collections import Counter


def failure_type(row):
    """Conservatively identify whole traces that isolate a single kind of mistake."""
    if row["correct"]:
        return None
    if not row["submitted"]:
        return "missing"
    if row.get("continued"):
        return "continued"
    text, _, answer = row["trace"].replace("−", "-").partition("<answer>")
    # The registered scorer already checked the unique terminal integer tag.
    final = int(answer.partition("</answer>")[0])
    words = row["question"].split()
    expected = [int(op+n) for op, n in zip(words[1::2], words[2::2], strict=True)]
    current, observed, exact = int(words[0]), [], True
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("$") and line.endswith("$"):
            line = line[1:-1].strip()
        m = re.fullmatch(r"([+-]?[0-9]+)\s*([+-])\s*([0-9]+)\s*=\s*([+-]?[0-9]+)", line)
        if not m or int(m[1]) != current:
            return "other"
        observed.append(int(m[2]+m[3]))
        exact &= current + observed[-1] == int(m[4])
        current = int(m[4])
    if current != final:
        return "other"
    if not exact:
        return "arithmetic" if observed == expected else "other"
    # Match the entire signed sequence. Repeated terms need no unique edit position.
    for i, term in enumerate(expected):
        if observed == expected[:i] + expected[i+1:]:
            return "omitted"
        if observed == expected[:i] + [-term] + expected[i+1:]:
            return "flipped"
    return "other"


def label_failures(examples):
    """Only annotate display copies. Never modify a score or count a failure twice."""
    counts = Counter()
    for row in examples:
        kind = failure_type(row)
        if kind:
            row["failure"] = kind
            counts[kind] += 1
    return dict(counts)
