"""Reproduce the published Study 15 statistics offline with Python 3.11+."""
from pathlib import Path
from collections import Counter, defaultdict
from statistics import median
import csv
import json
import math
import re
import runpy

ROOT = Path(__file__).resolve().parent / "studies" / "15"
ARMS = ("native", "fixed")


def load_csv(stem):
    with (ROOT / f"{stem}.csv").open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def truth(text):
    return {"True": True, "False": False}[text]


def compare(actual, expected):
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            compare(actual[key], expected[key])
    elif isinstance(expected, list):
        for x, y in zip(actual, expected, strict=True):
            compare(x, y)
    elif isinstance(expected, float):
        assert math.isclose(actual, expected, rel_tol=1e-11, abs_tol=1e-14), (actual, expected)
    else:
        assert actual == expected, (actual, expected)


def reading(data):
    stats = runpy.run_path(str(ROOT / "bounded.py"))
    summarize = stats["_summarize"]
    short, packet = load_csv("short"), load_csv("packet")
    assert len(short) == 4883 and len(packet) == 640
    for corpus, rows, cutoffs in (("short", short, 1), ("packet", packet, 0)):
        for row in rows:
            assert row["corpus"] == corpus
            row["width"] = int(row["width"])
            for arm in ARMS:
                row[arm] = truth(row[arm])
                if truth(row[arm + "_cutoff"]):
                    assert not row[arm]
        for arm in ARMS:
            assert sum(truth(r[arm + "_cutoff"]) for r in rows) == cutoffs
    linked = {r["id"]: r for r in short}
    grouped = defaultdict(list)
    for r in packet:
        ref = linked[r["ref"]]
        assert ref["doc"] == r["article"] and 32768 < r["width"]
        assert 0 < int(r["start"]) < r["width"]
        grouped[r["doc"]].append(r)
    assert len({r["article"] for r in packet}) == 640
    assert len(grouped) == 160
    perfect = []
    for group in grouped.values():
        assert sorted(int(r["depth"]) for r in group) == [1, 2, 3, 4]
        assert len({r["width"] for r in group}) == 1
        perfect.append(dict(group[0], **{a: all(r[a] for r in group) for a in ARMS}))
    compare(summarize(perfect)[0], data["packet_complete"])
    compare(summarize([linked[r["ref"]] for r in packet])[0], data["short_matched"])
    for depth in "1234":
        compare(summarize([r for r in packet if r["depth"] == depth])[0], data["depth"][depth])

    clean = [r for r in short if not truth(r["prior_overlap"])]
    def clustered(rows):
        return [dict(r, doc=r["cluster"]) for r in rows]
    for key, rows in (("short", short), ("packet", packet), ("near_clustered", clustered(short)),
                      ("without_near_test", clean), ("combined_sensitivity", clustered(clean))):
        x = stats["analyze"](rows, margin=5 if key == "packet" else 1)
        if key in ("short", "packet"):
            x["by_domain"] = {d: summarize([r for r in rows if r["domain"] == d])[0]
                              for d in {r["domain"] for r in rows}}
        compare(x, data[key])
        assert x["fixed_equivalent"] and x["margins_pp"]["1"]["passed"] == (key != "packet")
        lower, upper = x["interval_pp"]
        print(f"{key}: {x['n_docs']} units, {x['delta_pp']:+.3f} pp, 95% [{lower:+.3f}, {upper:+.3f}]")
    assert data["short"]["correct"] == {"native": 4522, "fixed": 4515}
    assert data["packet"]["correct"] == {"native": 545, "fixed": 545}


def writing(data):
    gen = runpy.run_path(str(ROOT / "generation15.py"))
    html = (ROOT / "writing.html").read_text(encoding="utf-8")
    samples = json.loads(re.search(r'<script type="application/json" id="data">(.*?)</script>', html)[1])
    rows = load_csv("writing")
    by_id = {(r["id"], r["arm"]): r for r in rows}
    assert len(by_id) == len(rows) == 96
    assert len(samples) == len({x["id"] for x in samples}) == 48
    counts = defaultdict(Counter)
    lengths = defaultdict(list)
    for sample in samples:
        identity, kind = sample["id"], sample["corpus"]
        domain, prompt, key = gen["_" + kind](int(identity.split("/")[1]) - 1)
        assert sample["request"] == prompt and sample["domain"] == domain
        for arm in ARMS:
            x = sample[arm]
            row = by_id[identity, arm]
            assert x["arm"] == arm and x["tokens"] == int(row["tokens"]) and row["finish"] == "stop"
            result = gen["grade"](dict(corpus=kind, key=key, id=identity, max_tokens=gen["LIMITS"][kind]),
                                  x["text"], row["finish"], x["tokens"])
            compare(result, x["grade"])
            for name in ("correct", "fact_count", "fact_hits", "copied_12grams", "format_ok", "length_ok", "repeated"):
                assert str(result[name]) == row[name]
            flags = [truth(row[k + "_flag"]) for k in ("judge", "second")]
            assert flags == [x[k]["material"] for k in ("judge", "second")]
            counts[kind, arm].update(passed=result["correct"], flags=all(flags), split=flags[0] != flags[1],
                                     fact_hits=result["fact_hits"], fact_count=result["fact_count"])
            lengths[kind, arm].append(x["tokens"])
    for (kind, arm), c in counts.items():
        ref = data["writing"][kind][arm]
        for field in ("passed", "fact_hits", "fact_count"):
            assert c[field] == ref[field]
        sizes = lengths[kind, arm]
        assert len(sizes) == 24 and min(sizes) == ref["min_tokens"] and max(sizes) == ref["max_tokens"]
        assert median(sizes) == ref["median_tokens"]
        assert sum(t >= 1000 for t in sizes) == ref["at_least"]["1000"]
        print(f"{kind} {arm}: {c['passed']}/24 strict passes, {c['flags']}/24 joint flags")
    assert [counts[k, a]["flags"] for k in ("free", "long") for a in ARMS] == [7, 11, 12, 13]
    assert sum(c["split"] for c in counts.values()) == 6


def supplement(data):
    rows = load_csv("supplement")
    keyed = {(r["doc"], r["arm"]): r for r in rows}
    docs = {r["doc"] for r in rows}
    assert len(rows) == len(keyed) == 24 and len(docs) == 12
    for d in docs:
        b, f = [keyed[d, a] for a in ARMS]
        assert b["correct"] == f["correct"] and b["prompt"] == f["prompt"]
    for a in ARMS:
        sub = [r for r in rows if r["arm"] == a]
        for r in sub:
            assert int(r["prompt"]) > 32768 and int(r["tokens"]) >= 512 and r["finish"] == "stop"
            matching = all(truth(r[f"excerpt_{j}_strict"]) and 4 <= int(r[f"excerpt_{j}_words"]) <= 10
                           for j in (1, 2))
            assert matching == truth(r["quotes_ok"])
            assert (matching and truth(r["form"]) and truth(r["correct"])) == truth(r["complete"])
        ref = data["supplement"][a]
        for field in ("valid", "correct", "complete", "form", "quotes_ok", "truncated"):
            assert sum(truth(r[field]) for r in sub) == ref[field]
        hits = [sum(truth(r[f"excerpt_{j}_{k}"]) for r in sub for j in (1, 2)) for k in ("strict", "relaxed")]
        assert hits == ([11, 14] if a == "native" else [8, 11])
        assert sum(int(r["tokens"]) for r in sub) == ref["total_tokens"]
        assert ref["correct"] == 7 and ref["complete"] == 1
        print(f"Extended {a}: 7/12 choices, {hits[0]}/24 exact excerpts, 1/12 complete")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with Python assertions enabled")
    summary = json.loads((ROOT / "summary.json").read_bytes())
    for arm, bpt in zip(ARMS, (98304, 58624)):
        g = summary["geometry"][arm]
        assert g["bpt"] == bpt and g["blocks"] * 32 * bpt == g["storage_bytes"] == g["view_bytes"]
        assert g["slot_count"] == (g["blocks"] - 1) * 32
    reading(summary)
    writing(summary)
    supplement(summary)
