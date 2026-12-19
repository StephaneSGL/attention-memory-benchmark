"""Recompute paired accuracy contrasts from the frozen Study 9 CSV. Standard Python 3.11+."""
import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import NormalDist

HERE = Path(__file__).resolve().parent
PINS = {
    "quality.csv": "016cdd9f35dda55f97b430f9fb3823d095bebcf913d7e42a124c7930b8238eb6",
    "summary.json": "57304060d73349a436c90c24f1b70b6e10744d1967e46acb96098e747c67b70f",
    "PROTOCOL.md": "a25a0f27a8928459e157fc46025bde091c9baa63a2ccb852d8d1a02229fa5b4b",
}
LABELS = {"pro":"MMLU-Pro", "mmlu":"MMLU", "mmlu_excluding_shared_stems":"MMLU subset"}
GRID = (0.10, 0.20, 0.25, 0.50)
ALPHA = 0.05


def cp_upper(k, n, tail=ALPHA/2):
    """One-sided Clopper-Pearson upper bound by inversion, for sparse binomial counts."""
    if not 0 <= k <= n or not 0 < tail < 1:
        raise ValueError("Invalid count or probability.")
    if k == n:
        return 1.0  # also covers zero observed discordances
    terms = [math.log(math.comb(n, j)) for j in range(k + 1)]
    lo, hi = 0.0, 1.0
    for _ in range(60):
        p = (lo + hi) / 2
        if p in (lo, hi):
            break
        a, b = math.log(p), math.log1p(-p)
        cdf = math.fsum(math.exp(v + j*a + (n-j)*b) for j, v in enumerate(terms))
        if cdf > tail:
            lo = p
        else:
            hi = p
    return hi


def bounded(gains, losses, n):
    """Separate conservative upper bounds for the difference and its negative."""
    disagreements = gains + losses
    d = cp_upper(disagreements, n)
    def upper(success):
        # If the true conditional success rate is <= 1/2, zero is already
        # an upper bound. Otherwise use the product of both upper limits.
        return 100 * d * max(0, 2 * cp_upper(success, disagreements) - 1)
    return [-upper(losses), upper(gains)]


def mcnemar(gains, losses):
    n = gains + losses
    def tail(k):
        return sum(math.comb(n, j) for j in range(k + 1)) / (1 << n)
    return {"one_sided_greater": tail(losses),
            "two_sided": min(1.0, 2*tail(min(gains, losses)))}


def normal_tost(delta, se):
    if se is None or se <= 0:
        return None
    def interval(q):
        radius = NormalDist().inv_cdf(q) * se
        return [delta - radius, delta + radius]
    def upper_tail(z):
        return math.erfc(z / math.sqrt(2)) / 2
    grid = {}
    for margin in GRID:
        lower = upper_tail((margin + delta) / se)
        upper = upper_tail((margin - delta) / se)
        grid[f"{margin:.2f}"] = {"p_lower":lower, "p_upper":upper,
                               "p_tost":max(lower, upper), "inside":max(lower, upper) < ALPHA}
    return {"ci90_pp":interval(1-ALPHA), "ci95_pp":interval(1-ALPHA/2), "tost":grid}


def contrast(rows, control):
    aggregated = defaultdict(lambda: [0, 0])
    gains = losses = 0
    for r in rows:
        x = r["guided"] - r[control]
        gains += int(x == 1)
        losses += int(x == -1)
        group = aggregated[r["stem"]]
        group[0] += 1
        group[1] += x
    n, clusters = len(rows), len(aggregated)
    mean = (gains - losses) / n
    residual_sum = math.fsum((score - size*mean)**2 for size, score in aggregated.values())
    se = 100 * math.sqrt(residual_sum * clusters / (clusters-1)) / n if clusters > 1 else None
    return {"n":n, "stems":clusters, "gains":gains, "losses":losses, "delta_pp":mean*100,
            "cluster_se_pp":se, "cluster_normal":normal_tost(mean*100, se),
            "mcnemar":mcnemar(gains, losses)}


def verify(x, reference):
    assert (x["gains"],x["losses"]) == (reference["gains"],reference["losses"])
    assert math.isclose(x["mcnemar"]["two_sided"], reference["mcnemar_p"], abs_tol=1e-14)
    for i, val in enumerate(reference["accuracy_pp"]["ci95"]):
        assert abs(val - x["cluster_normal"]["ci95_pp"][i]) < 1e-12


def analyze(suites, reference):
    output = {"analysis":"Study 9 post-hoc accuracy sensitivity",
              "source_sha256":PINS, "margins_pp":list(GRID), "alpha":ALPHA,
              "contrast":"Guided minus comparator", "suites":{}}
    for suite, rows in suites.items():
        block = output["suites"][suite] = {}
        first = {}
        for r in rows:
            first.setdefault(r["stem"], r)
        for arm in ("native", "fixed"):
            key = "guided_vs_" + arm
            x = block[key] = contrast(rows, arm)
            verify(x, reference[suite]["pairs"][key])
            sub = x["first_per_stem"] = contrast(list(first.values()), arm)
            verify(sub, reference[suite]["first_per_stem"]["pairs"][key])
            bounds = bounded(sub["gains"], sub["losses"], sub["n"])
            sub["conservative_bounds_pp"] = bounds
            sub["inside_bounds"] = {f"{m:.2f}": -m < bounds[0] and bounds[1] < m for m in GRID}
    return output
