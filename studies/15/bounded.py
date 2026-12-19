"""Study 15. Fixed minus BF16 exact accuracy with equal weight per document."""
from collections import defaultdict
from fractions import Fraction
import math


ARMS = ("native", "fixed")
BET = Fraction(4, 5)
ALPHA = Fraction(1, 40)
MARGINS_PP = (0.25, 1, 2, 3, 5)
NATIVE_FLOOR_PCT = 60
BINS = ("<8192", "8192-16383", "16384-32767", ">=32768")


def _validate(rows):
    seen, corpora = set(), {}
    if not rows:
        raise ValueError("No held-out questions")
    for r in rows:
        if not isinstance(r, dict) or not all(
            isinstance(r.get(k), str) and r[k] and r[k].strip() == r[k]
            for k in ("id", "doc", "corpus")
        ):
            raise ValueError("Expected unambiguous question, document and corpus names")
        if r["id"] in seen:
            raise ValueError("Duplicate question ID")
        seen.add(r["id"])
        if corpora.setdefault(r["doc"], r["corpus"]) != r["corpus"]:
            raise ValueError("One document assigned to multiple corpora")
        if r.get("pilot") or r.get("split") in ("pilot", "train", "calibration"):
            raise ValueError("Expected evaluation questions only")
        if type(r.get("width")) is not int or r["width"] < 1:
            raise ValueError("Expected a positive prompt length")
        if any(type(r.get(a)) is not bool for a in ARMS):
            raise ValueError("Expected two Boolean exact-answer grades")


def _summarize(rows):
    documents = defaultdict(list)
    for r in rows:
        documents[r["doc"]].append(r)
    n, k = len(rows), len(documents)
    rates = {a: [Fraction(sum(r[a] for r in doc), len(doc)) for doc in documents.values()]
             for a in ARMS}
    differences = [f - b for f, b in zip(rates["fixed"], rates["native"])]
    correct = {a: sum(r[a] for r in rows) for a in ARMS}
    accuracy = {a: 100 * sum(rates[a]) / k for a in ARMS}
    both = sum(r["native"] and r["fixed"] for r in rows)
    summary = dict(
        n=n, n_docs=k, correct=correct,
        question_accuracy_pct={a: 100 * correct[a] / n for a in ARMS},
        question_delta_pp=100 * (correct["fixed"] - correct["native"]) / n,
        gains=correct["fixed"] - both, losses=correct["native"] - both,
        both_correct=both, both_wrong=n - sum(correct.values()) + both,
        accuracy_pct={a: float(accuracy[a]) for a in ARMS},
        delta_pp=float(accuracy["fixed"] - accuracy["native"]),
        documents_gained=sum(d > 0 for d in differences),
        documents_lost=sum(d < 0 for d in differences),
        min_tokens=min(r["width"] for r in rows), max_tokens=max(r["width"] for r in rows),
    )
    return summary, differences, accuracy["native"]


def _inference(differences):
    n = len(differences)
    # Each document contributes a single bounded factor to each direction.
    upper = math.prod(1 - BET*d for d in differences)
    lower = math.prod(1 + BET*d for d in differences)
    tests = {}
    for margin in MARGINS_PP:
        numerator = (1 - BET * Fraction(margin) / 100) ** n
        hi, lo = min(1, numerator / upper), min(1, numerator / lower)
        p = max(hi, lo)
        tests[str(margin)] = dict(p_at_or_below_lower=float(lo), p_at_or_above_upper=float(hi),
                                  p_tost=float(p), passed=p < ALPHA)

    def limit(sign):
        # Only the display bounds use floating-point logs.
        log_product = math.fsum(math.log1p(float(sign*BET*d)) for d in differences)
        return min(100.0, -100 * math.expm1((math.log(float(ALPHA)) + log_product) / n) / float(BET))

    return dict(interval_pp=[-limit(1), limit(-1)], margins_pp=tests,
                alpha=float(ALPHA), coverage_at_least=float(1 - 2*ALPHA))


def analyze(rows,margin=5):
    """Analyze the complete manifest after paired answer grading and pilot removal."""
    rows = list(rows)
    _validate(rows)
    pooled, differences, native_pct = _summarize(rows)
    tests = _inference(differences)
    floor = native_pct >= NATIVE_FLOOR_PCT
    by_corpus, by_length = defaultdict(list), defaultdict(list)
    for r in rows:
        by_corpus[r["corpus"]].append(r)
        index = sum(r["width"] >= t for t in (8192, 16384, 32768))
        by_length[BINS[index]].append(r)
    return dict(**pooled, **tests, margin_pp=margin, native_floor_pct=NATIVE_FLOOR_PCT,
                native_floor_pass=floor, fixed_equivalent=floor and tests["margins_pp"][str(margin)]["passed"],
                by_corpus={k: _summarize(by_corpus[k])[0] for k in sorted(by_corpus)},
                by_length={k: _summarize(by_length[k])[0] for k in BINS if k in by_length})
