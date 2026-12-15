"""Rank exploratory candidates using complete, independently checked pairs."""

import math
from statistics import median

from .metrics import validate_metric


def paired_gain(evaluation):
    """Return median fractional gain after both median and majority wins."""
    if evaluation.get("verdict") != "PASS":
        return None
    a = evaluation["baseline"]["values"]
    b = evaluation["candidate"]["values"]
    if not a or len(a) != len(b):
        return None
    direction = evaluation["direction"]
    if direction not in {"minimize", "maximize"}:
        raise ValueError("Invalid metric direction")
    a = [validate_metric("baseline", x) for x in a]
    b = [validate_metric("candidate", x) for x in b]
    sign = 1 if direction == "minimize" else -1
    gains = [sign * (x - y) / x for x, y in zip(a, b, strict=True)]
    if 2 * sum(g > 0 for g in gains) <= len(a):
        return None
    if sign * (median(a) - median(b)) <= 0:
        return None
    return median(gains) if all(map(math.isfinite, gains)) else None
