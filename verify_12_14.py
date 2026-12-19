"""Recompute the reported metrics from public cache measurements and paired grades."""
from collections import Counter, defaultdict
from pathlib import Path
import csv
import json
import math
import re

DATA = Path(__file__).resolve().parent / "studies/12-14"


def load(name):
    with (DATA / (name + ".csv")).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def viewer(name, pattern):
    html = (DATA / (name + ".html")).read_text(encoding="utf-8")
    return json.loads(re.search(pattern, html)[1])


def flag(x):
    return {"True": True, "False": False}[x]


def interval(values):
    # Invert the bounded two one-sided tests at 5% per tail.
    def limit(sign):
        log_e = math.fsum(math.log1p(sign * 0.8 * x) for x in values)
        return -125 * math.expm1((math.log(0.05) + log_e) / len(values))
    return [round(-limit(1), 2), round(limit(-1), 2)]


def serving():
    layers, steps, runs = load("12-layer-views"), load("12-scheduler"), load("12-load")
    assert (len(layers), len(steps), len(runs)) == (96, 5012, 28)
    for arm, blocks, bpt in [("native", 5461, 98304), ("guided", 9157, 58624)]:
        members = [x for x in layers if x["arm"] == arm]
        assert len({x["name"] for x in members}) == 48
        assert sum(int(x["page"]) for x in members) == 32 * bpt
        assert sum(int(x["nbytes"]) for x in members) == 32 * blocks * bpt
        assert all(int(x["nbytes"]) == blocks * int(x["page"]) for x in members)
        assert [i for i, x in enumerate(members) if x["dtype"] == "torch.bfloat16"] == (
            list(range(48)) if arm == "native" else [1, 3, 5, 7, 16, 18, 29, 30])
        print("12", arm, bpt, "bytes/token,", (blocks-1)*32, "usable slots")
    traces = defaultdict(list)
    for x in steps:
        traces[x["arm"], x["batch"]].append(x)
    grouped = defaultdict(list)
    for r in runs:
        n = int(r["n"])
        trace = traces[r["arm"], r["batch"]]
        assert len(trace) == int(r["steps"])
        assert max(int(t["decoding"]) for t in trace) == int(r["peak_decode"])
        assert sum(int(t["decoding"]) == n for t in trace) == int(r["full_steps"])
        assert sum(int(t["preemptions"]) for t in trace) == int(r["preemptions"])
        assert int(r["output"]) == 128*n
        assert math.isclose(128*n/float(r["elapsed"]), float(r["output_tps"]))
        grouped[int(r["width"]), n, r["arm"]].append(r)
    table = load("12-throughput")
    assert len(table) == 7
    for q in table:
        w, n = int(q["prompt"]), int(q["concurrent_requests"])
        rates = []
        for arm in ("native", "guided"):
            pair = grouped[w, n, arm]
            assert sorted(x["rep"] for x in pair) == ["0", "1"]
            rate = 256*n / sum(float(x["elapsed"]) for x in pair)
            assert math.isclose(rate, float(q[arm + "_tps"]))
            rates.append(rate)
            if (w, n) == (32768, 8):
                assert all(int(x["peak_decode"]) == (8 if arm == "guided" else 5) for x in pair)
                if arm == "guided":
                    assert all(x["full_steps"] == "70" and x["preemptions"] == "0" for x in pair)
        delta = 100*(rates[1]/rates[0]-1)
        assert math.isclose(delta, float(q["delta_pct"]))
        if (w, n) == (32768, 8):
            assert [round(r, 2) for r in rates] == [25.90, 21.27]
            print("12", w, "x", n, "pooled change", round(delta, 1), "%")
    graded = load("12-quality")
    assert len(graded) == len({(x["item"],x["arm"]) for x in graded}) == 40
    assert len({r["item"] for r in graded}) == 20
    assert [sum(flag(y["correct"]) for y in graded if y["arm"] == a) for a in ("native","guided")] == [0,1]


def synthetic():
    rows = load("13-grades")
    arms = ("native", "guided", "fixed", "output", "joint")
    display = {x["id"]: x for x in viewer("13-compare", r'id="dataset">(.*?)</script>')}
    assert len(rows) == 1920 and len(display) == 384
    items = defaultdict(dict)
    for x in rows:
        k, a, ok = x["item"], x["arm"], flag(x["correct"])
        assert x["finish"] == "stop" or not ok
        ref = display[k]
        assert (ref["kind"], ref["depth"], ref["width"]) == (x["kind"], int(x["depth"]), int(x["width"]))
        assert ref["responses"][a] == dict(ok=ok, tokens=int(x["tokens"]), finish=x["finish"])
        assert a not in items[k]
        items[k][a] = ok
    assert len(items) == 384 and all(set(x)==set(arms) for x in items.values())
    assert Counter(x["arm"] for x in rows if x["finish"]=="length") == {a:1 for a in arms}
    for w, counts, ci in [(8192, [153,148,151,149,150], [-6.99,0.04]),
                          (32768, [150,148,151,149,152], [-3.98,1.18])]:
        group = [v for k,v in items.items() if display[k]["width"]==w]
        assert len(group)==192 and [sum(v[a] for v in group) for a in arms]==counts
        assert interval([v["guided"]-v["native"] for v in group]) == ci
        print("13", w, "correct", dict(zip(arms, counts)), "Guided interval", ci)
    d = Counter(v["joint"]-v["output"] for v in items.values())
    assert d == {1:5, -1:1, 0:378}
    n = d[1]+d[-1]
    assert sum(math.comb(n,i) for i in range(d[1], n+1))/2**n == 0.109375
    assert sum(len(set(x.values()))>1 for x in items.values())==11


def public_documents():
    rows = load("14-grades")
    display = viewer("14-compare", r'const data=(.*);')
    assert len(rows) == len(set(x["item"] for x in rows)) == 2266
    for r, entry in zip(rows, display["rows"], strict=True):
        ok, alt = flag(r["native"]), flag(r["fixed"])
        outcome = ("Both right" if ok else "Gain") if alt else ("Loss" if ok else "Both wrong")
        assert entry == [r["corpus"]+"/"+r["item"],r["doc"],r["corpus"],r["domain"],int(r["width"]),ok,alt,outcome]
    assert [sum(flag(r[a]) for r in rows) for a in ("native","fixed")] == [1854,1856]
    assert Counter(flag(r["fixed"])-flag(r["native"]) for r in rows) == {1:19,-1:17,0:2230}
    long = [r for r in rows if int(r["width"])>32768]
    assert len(long)==64 and [sum(flag(r[a]) for r in long) for a in ("native","fixed")]==[31,30]
    for unit,n,change,ci in [("doc",294,0.37,[-3.14,4.10]),("cluster",287,0.38,[-3.21,4.20])]:
        groups=defaultdict(list)
        for r in rows:
            groups[r[unit]].append(r)
        assert len(groups)==n
        rates=[[sum(flag(q[a]) for q in group)/len(group) for a in ("native","fixed")] for group in groups.values()]
        delta=[f-b for b,f in rates]
        assert round(100*math.fsum(delta)/n,2)==change and interval(delta)==ci
        if unit=="doc":
            assert [round(100*math.fsum(z)/n,2) for z in zip(*rates)]==[59.92,60.29]
        print("14",n,unit,"groups, change",change,"interval",ci)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run Python without -O to enable checks.")
    serving()
    synthetic()
    public_documents()
