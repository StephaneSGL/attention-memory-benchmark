"""Paired choice evaluation. All contrasts subtract the second policy.

The two-sided McNemar p-value assumes independent discordant pairs. The
approximate 95% normal intervals instead cluster the residuals by question
stem. A zero variance estimate supplies no usable normal interval. Restricting
to the lowest original index per stem gives a second, deterministic analysis.
"""
import math
import re
from collections import defaultdict
from statistics import NormalDist

ARMS = ("native", "guided", "fixed")
CONTRASTS = (("guided", "fixed"), ("guided", "native"), ("fixed", "native"))
Z = NormalDist().inv_cdf(0.975)
ROUTES = 96


def mcnemar(gains, losses):
    """Exact conditional two-sided binomial tail with integer arithmetic."""
    n = gains + losses
    term = tail = 1
    for j in range(1, min(gains, losses) + 1):
        term = term * (n - j + 1) // j
        tail += term
    return min(1.0, 2 * tail / (1 << n))


def _effect(differences, stems, scale):
    n = len(stems)
    mean = math.fsum(differences) / n
    residuals = defaultdict(list)
    for stem, value in zip(stems, differences, strict=True):
        residuals[stem].append(value - mean)
    g = len(residuals)
    delta = mean * scale
    if g < 2:
        return dict(delta=delta, se=None, ci95=None)
    ss = math.fsum(math.fsum(group) ** 2 for group in residuals.values())
    se = scale * math.sqrt(g / (g - 1) * ss) / n
    interval = [delta - Z * se, delta + Z * se] if se else None
    return dict(delta=delta, se=se, ci95=interval)


def _summarize(groups):
    n = len(groups)
    stems = [g["native"]["stem"] for g in groups]
    native_correct = sum(g["native"]["correct"] for g in groups)
    arms = {}
    for arm in ARMS:
        correct = sum(g[arm]["correct"] for g in groups)
        saved = sum(g[arm]["correct"] * g["native"]["correct"] for g in groups)
        same = sum(g[arm]["response_group"] == g["native"]["response_group"] for g in groups)
        flips = sum(g[arm]["flips"] for g in groups)
        arms[arm] = dict(n=n, correct=correct, accuracy_pct=100 * correct / n,
                         mean_nll=math.fsum(g[arm]["nll"] for g in groups) / n,
                         identical_native=same, native_correct_retained=saved,
                         retention_pct=100 * saved / native_correct if native_correct else None,
                         flips=flips, set_changed_pct=100 * flips / (n * ROUTES))
    pairs = {}
    for a, b in CONTRASTS:
        def diff(field):
            return [g[a][field] - g[b][field] for g in groups]
        hits = diff("correct")
        wins, losses = hits.count(1), hits.count(-1)
        pairs[a + "_vs_" + b] = dict(
            gains=wins, losses=losses, ties=n-wins-losses, mcnemar_p=mcnemar(wins, losses),
            accuracy_pp=_effect(hits, stems, 100),
            nll_nats=_effect(diff("nll"), stems, 1),
            set_change_pp=_effect(diff("flips"), stems, 100 / ROUTES))
    return dict(n=n, stems=len(set(stems)), arms=arms, pairs=pairs)
