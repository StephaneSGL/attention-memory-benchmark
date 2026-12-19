"""Recompute paired answers and format transitions from study 7 numeric records."""
import csv
import hashlib
import json
import math
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parents[1] / "data"
SPLITS = {"arc": 1172, "gsm": 1319}
ALL_ARMS = {"native", "fixed", "guided", "rand0", "rand1", "rand2"}
ARMS = ("native", "fixed", "guided")
COUNT_FIELDS = ("stopped", "correct", "leading_valid", "leading_correct", "format_valid")
if not __debug__:
    raise RuntimeError("Run with assertions enabled")


def load(table):
    p = DATA / ("independent_" + table + ".csv")
    with p.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream)), hashlib.sha256(p.read_bytes()).hexdigest()


def read_trials():
    records = defaultdict(dict)
    trials, sha = load("trials")
    assert len(trials) == sum(SPLITS.values()) * len(ALL_ARMS)
    for r in trials:
        key = (r["split"], int(r["batch"]), int(r["position"]))
        arm = r["arm"]
        assert arm not in records[key]
        item = {f: int(r[f]) for f in (*COUNT_FIELDS, "input_tokens", "flips")}
        assert all(item[f] in (0, 1) for f in COUNT_FIELDS)
        assert 0 <= item["flips"] <= 96 and (arm != "native" or item["flips"] == 0)
        assert item["format_valid"] <= item["stopped"]
        assert item["leading_correct"] <= item["leading_valid"]
        assert item["correct"] == item["leading_correct"] * item["format_valid"]
        records[key][arm] = item
    assert set(records) == {(s, j//24, j%24) for s, n in SPLITS.items() for j in range(n)}
    for row in records.values():
        assert set(row) == ALL_ARMS
        assert len({a["input_tokens"] for a in row.values()}) == 1
    return records, sha


def state(item):
    answer = "right" if item["leading_correct"] else "wrong" if item["leading_valid"] else "unreadable"
    fmt = "valid" if item["format_valid"] else "extra_or_other" if item["stopped"] else "no_stop"
    return answer + "_" + fmt


def signs(x):
    return "wins" if x > 0 else "losses" if x < 0 else "ties"


def cp_interval(k, n):
    """95% Clopper-Pearson interval for the conditional win probability."""
    if n == 0:
        return None

    def cutoff(k_exclusive):
        lo, hi = 0., 1.
        for _ in range(64):
            mid = (lo + hi) / 2
            tail = math.fsum(math.comb(n, j) * mid**j * (1.-mid)**(n-j)
                             for j in range(k_exclusive, n+1))
            if tail > .025:
                hi = mid
            else:
                lo = mid
        return (lo + hi) / 2

    return [cutoff(k) if k else 0., 1 - cutoff(n-k) if k < n else 1.]


def exact(wins, losses):
    n = wins + losses
    p = min(1., sum(math.comb(n, j) for j in range(min(wins, losses)+1)) * 2 / 2**n)
    return dict(wins=wins, losses=losses, discordant=n, exact_two_sided_p=p,
                conditional_win_probability_95=cp_interval(wins, n))


def contrast(rows, endpoint):
    changes = defaultdict(list)
    by_route = defaultdict(Counter)
    changes_by_rule = defaultdict(Counter)
    for (split, *_), r in rows:
        a, b = r["guided"], r["fixed"]
        delta = a[endpoint] - b[endpoint]
        changes[split].append(delta)
        route = a["flips"] - b["flips"]
        advantage = "fewer" if route < 0 else "more" if route > 0 else "equal"
        by_route[advantage][signs(delta)] += 1
        if delta:
            if a["leading_correct"] == b["leading_correct"]:
                assert a["leading_correct"] and a["format_valid"] != b["format_valid"]
                reason = "both_right_format_only" if a["stopped"] and b["stopped"] else "both_right_no_stop"
            elif a["format_valid"] == b["format_valid"]:
                reason = "leading_correctness_only"
            else:
                reason = "leading_correctness_and_format"
            changes_by_rule[reason][signs(delta)] += 1
    total = sum(changes.values(), [])
    n = len(total)
    diff = sum(total) * 100 / n
    se = math.sqrt(sum(len(v) * statistics.variance(v) for v in changes.values())) * 100 / n
    half_width = statistics.NormalDist().inv_cdf(.975) * se
    paired = exact(total.count(1), total.count(-1))
    route_wins = by_route["fewer"]["wins"] + by_route["more"]["losses"]
    route_losses = by_route["fewer"]["losses"] + by_route["more"]["wins"]
    return dict(**paired, ties=total.count(0), difference_pp=diff,
                approximate_95_pp=[diff-half_width, diff+half_width],
                changes_by_rule=changes_by_rule,
                by_guided_set_changes_relative_to_fixed=by_route,
                fewer_changes_selects_correct_versus_incorrect_on_untied_pairs=exact(route_wins, route_losses),
                equal_changes_on_disagreements=paired["discordant"]-route_wins-route_losses)


def analyze(items):
    rows = [r for key, r in items]
    policies = {}
    for a in ARMS:
        policy = dict(states=Counter(state(r[a]) for r in rows),
                      changed_expert_sets=sum(r[a]["flips"] for r in rows))
        for field in ("correct", "leading_correct"):
            held = sum(r[a][field] and r["native"][field] for r in rows)
            policy[field] = dict(total=sum(r[a][field] for r in rows), retained_native_correct=held,
                                 lost_native_correct=sum(r["native"][field] for r in rows)-held,
                                 gained_native_wrong=sum(r[a][field] for r in rows)-held)
        policies[a] = policy
    return dict(n=len(items), policies=policies,
                transition_fixed_to_guided=Counter(state(r["fixed"])+" -> "+state(r["guided"]) for r in rows),
                strict=contrast(items, "correct"), leading=contrast(items, "leading_correct"))


def main():
    data, trials_sha = read_trials()
    results = {s: analyze([(k, v) for k, v in data.items() if s == "all" or k[0] == s])
               for s in (*SPLITS, "all")}
    # Cross-check after recomputation. Summary records never supply inputs to the contrasts.
    pairs, pairs_sha = load("pairs")
    matching_pairs = [r for r in pairs if r["arm"] == "guided" and r["reference"] == "fixed"]
    assert len(matching_pairs) == 3 and {r["split"] for r in matching_pairs} == {*SPLITS, "all"}
    for r in matching_pairs:
        for endpoint, prefix in [("strict", ""), ("leading", "leading_")]:
            x = results[r["split"]][endpoint]
            for label, field in [("wins", "gains"), ("losses", "losses"),
                                 ("exact_two_sided_p", "mcnemar_p"), ("difference_pp", "accuracy_pp")]:
                assert math.isclose(x[label], float(r[prefix+field]), abs_tol=1e-10)
            for i, suffix in enumerate(["lo", "hi"]):
                assert math.isclose(x["approximate_95_pp"][i], float(r[prefix+"accuracy_"+suffix]), abs_tol=1e-10)
    payload = {
        "source_sha256": {"independent_trials.csv": trials_sha, "independent_pairs.csv": pairs_sha},
        "comparison": "Guided minus Fixed, paired by split, batch and position.",
        "scope": "Study 7 reanalysis. The leading rubric, format decomposition and routing subgroups are exploratory.",
        "definitions": {
            "strict": "Primary exact stopped answer within twelve tokens.",
            "leading": "Leading extracted answer scored even with trailing material or no stop.",
            "right_wrong": "Correctness of the leading extraction, not a judgment of full answer quality.",
            "valid": "Requested answer format and normal stop. Extra_or_other means stopped without matching format. No_stop reached the token cap.",
            "uncertainty": "Two-sided exact McNemar p and exact 95% Clopper-Pearson bounds for the conditional probability of a win among disagreements. Difference bounds are approximate paired 95% normal intervals in percentage points, stratifying splits and holding their observed sizes fixed. No multiplicity correction.",
            "routing": "Fewer or more changed expert sets relative to the native model on the same input. Differences do not identify a causal effect. Route agreement is measured on the two conditioning tokens only.",
        },
        "results": results,
    }
    (HERE/"reanalysis.json").write_text(json.dumps(payload, indent=2, allow_nan=False, sort_keys=True)+"\n")
    for s, v in results.items():
        print(s, v["n"])
        for f in ("strict", "leading"):
            q = v[f]
            print(f, q["wins"], q["losses"], q["exact_two_sided_p"], q["approximate_95_pp"], q["changes_by_rule"])
            print("Fewer flips on discordant pairs", q["fewer_changes_selects_correct_versus_incorrect_on_untied_pairs"])


if __name__ == "__main__":
    main()
