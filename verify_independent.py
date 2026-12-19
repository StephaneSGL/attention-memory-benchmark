"""Recompute the independent study using only the de-identified numeric tables."""
import argparse, csv, hashlib, json, math
from pathlib import Path
from statistics import variance

if not __debug__:
    raise RuntimeError("Run without -O to retain validation checks")

SIZES = {"arc": 1172, "gsm": 1319}
BATCH = 24
ARMS = ("native", "guided", "fixed", "rand0", "rand1", "rand2")
RANDOM = ARMS[3:]
ROUTES = 48 * 2
REVISION = "0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe"
HEADERS = {
    "trials": "split batch arm position input_tokens output_tokens stopped format_valid correct "
              "leading_valid leading_correct same_first same_tokens flips slots_lost top1_flips",
    "batches": "split batch arm rank questions width steps logits_equal bf16_bytes int8_bytes "
               "scale_bytes metadata_bytes start_bytes end_bytes allocated_before allocated_after_pre "
               "allocated_after_decode peak_pre_bytes peak_decode_bytes prefill_s decode_s tv_sum",
    "layers": "split batch arm layer protected flips",
}


def sha(value):
    return hashlib.sha256(json.dumps(value, separators=(",", ":")).encode()).hexdigest()


def protected():
    result = {"native": list(range(48)), "guided": [1, 3, 5, 7, 16, 18, 29, 30],
              "fixed": list(range(3, 48, 6))}
    for seed, arm in enumerate(RANDOM):
        ranked = sorted(range(48), key=lambda k: sha(["frozen-protection", seed, k]))
        result[arm] = sorted(ranked[:8])
    return result


def arm_order(number):
    shift = number % len(ARMS)
    seq = ARMS[shift:] + ARMS[:shift]
    return seq[::-1] if (number // len(ARMS)) % 2 else seq


def storage(arm, b, width, extra=0):
    """Count vector bytes, including left padding and four-byte pad lengths."""
    compressed = 0 if arm == "native" else 40
    vectors = b * 2 * 4
    bf = vectors * 128 * 2 * ((48 - compressed) * width + 48 * extra)
    quant = vectors * 128 * compressed * width
    scales = vectors * 2 * compressed * width
    meta = 4 * b if compressed else 0
    return dict(bf16=bf, int8=quant, scales=scales, meta=meta, total=bf+quant+scales+meta,
                width=width+extra, freed=2*compressed, layers=48)


def table(folder, name):
    return folder / ("independent_" + name + ".csv")


def load(folder, name):
    with table(folder, name).open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        if name in HEADERS:
            assert reader.fieldnames == HEADERS[name].split()
        rows = list(reader)
    for row in rows:
        for key, value in row.items():
            if key in ("arm", "split", "reference") or value == "":
                continue
            try:
                row[key] = int(value)
            except ValueError:
                row[key] = float(value)
                assert math.isfinite(row[key])
    return rows


def indexed(rows, fields):
    keys = fields.split()
    out = {tuple(r[k] for k in keys): r for r in rows}
    assert len(out) == len(rows), fields
    return out


def validate(trials, batches, layers, partial=False):
    """Validate all expected split, batch, arm, position and layer combinations."""
    ts = indexed(trials, "split batch arm position")
    bs = indexed(batches, "split batch arm")
    ls = indexed(layers, "split batch arm layer")
    keep = protected()
    assert len(bs) % 6 == 0 and len(ls) == len(bs) * 48
    assert len(ts) == sum(row["questions"] for row in bs.values())
    number = count = 0
    for split, size in SIZES.items():
        prev = 0
        for batch, begin in enumerate(range(0, size, BATCH)):
            if partial and number * 6 == len(bs):
                break
            b = min(BATCH, size - begin)
            ref = [ts[split, batch, "native", j] for j in range(b)]
            lengths = [x["input_tokens"] for x in ref]
            assert 0 < min(lengths) and [prev, *lengths] == sorted([prev, *lengths])
            width = prev = max(lengths)
            for rank, arm in enumerate(arm_order(number)):
                key = (split, batch, arm)
                row = bs[key]
                assert (row["questions"], row["width"], row["rank"], row["steps"]) == (b, width, rank, 4)
                start, end = storage(arm, b, width), storage(arm, b, width, 4)
                for k, field in zip(("bf16", "int8", "scales", "meta", "total"),
                                    ("bf16", "int8", "scale", "metadata", "start")):
                    assert row[field + "_bytes"] == start[k]
                assert row["end_bytes"] == end["total"]
                assert all(math.isfinite(row[k]) and row[k] > 0 for k in ("prefill_s", "decode_s"))
                assert row["peak_pre_bytes"] >= max(row["allocated_before"], row["allocated_after_pre"])
                assert row["peak_decode_bytes"] >= row["allocated_after_decode"] > 0
                assert 0 < row["allocated_before"] and 0 < row["allocated_after_pre"]
                assert 0 <= row["tv_sum"] <= 1.02 * b * ROUTES
                assert row["logits_equal"] in (0, 1)
                if arm == "native":
                    assert row["tv_sum"] == 0 and row["logits_equal"] == 1
                flipped = 0
                for j, native in enumerate(ref):
                    q = ts[key + (j,)]
                    assert q["input_tokens"] == lengths[j] and 1 <= q["output_tokens"] <= 12
                    assert 0 <= q["correct"] <= q["format_valid"] <= q["stopped"] <= 1
                    assert q["correct"] <= q["leading_correct"] <= q["leading_valid"] <= 1
                    assert q["format_valid"] <= q["leading_valid"]
                    assert q["stopped"] or q["output_tokens"] == 12
                    assert 0 <= q["same_tokens"] <= q["same_first"] <= 1
                    if q["same_tokens"]:
                        assert all(q[k] == native[k] for k in ("correct", "stopped", "output_tokens",
                                                              "format_valid", "leading_valid", "leading_correct"))
                    assert 0 <= q["flips"] <= ROUTES and 0 <= q["top1_flips"] <= ROUTES
                    assert q["flips"] <= q["slots_lost"] <= 8 * q["flips"]
                    if arm == "native":
                        assert q["same_tokens"] == 1 and q["flips"] == q["top1_flips"] == 0
                    flipped += q["flips"]
                per_layer = [ls[key + (i,)] for i in range(48)]
                assert [l["layer"] for l in per_layer if l["protected"]] == keep[arm]
                assert all(l["protected"] in (0, 1) and 0 <= l["flips"] <= b * 2 for l in per_layer)
                assert sum(l["flips"] for l in per_layer) == flipped
            number += 1
            count += b
    assert number * 6 == len(bs) and count * 6 == len(ts)
    if not partial:
        assert number == 104 and count == 2491 and len(ts) == 14946
    return count


def mcnemar(gains, losses):
    """Two-sided exact test conditional on the number of discordant answers."""
    n = gains + losses
    return min(1.0, sum(math.comb(n, k) for k in range(min(gains, losses) + 1)) * 2 / (1 << n))


def paired(values, scale):
    """95% normal interval for paired means with fixed observed split weights."""
    n = sum(map(len, values))
    mean = scale * math.fsum(map(math.fsum, values)) / n
    if not any(x for block in values for x in block):
        # A nonzero mean requires discordance. Bound its probability when
        # no discordance is observed, including for the fractional reference.
        upper = -100 * math.expm1(math.log(.05) / n)
        return mean, -upper, upper
    se = scale * math.sqrt(math.fsum(len(v) * variance(v) for v in values)) / n
    radius = 1.959963984540054 * se
    return mean, mean - radius, mean + radius


def contrast(split, arm, reference, rows):
    others = RANDOM if reference == "random_mean" else [reference]

    def differences(field):
        return [[a[field] - sum(o[field] for o in other) / len(others)
                 for a, *other in zip(block[arm], *(block[o] for o in others), strict=True)]
                for block in rows]

    flips = differences("flips")
    diff, lo, hi = paired(flips, 100 / ROUTES)
    n = sum(map(len, flips))
    result = dict(split=split, arm=arm, reference=reference, questions=n)
    for field, prefix in [("correct", ""), ("leading_correct", "leading_")]:
        acc = differences(field)
        delta, low, high = paired(acc, 100)
        gains = sum(x > 0 for b in acc for x in b)
        losses = sum(x < 0 for b in acc for x in b)
        fields = dict(gains=gains, losses=losses, tied=n-gains-losses,
                      accuracy_pp=delta, accuracy_lo=low, accuracy_hi=high,
                      mcnemar_p=mcnemar(gains, losses) if len(others) == 1 else "")
        result.update({prefix + key: value for key, value in fields.items()})
    return dict(**result, flips_delta=math.fsum(map(math.fsum, flips)), flips_per_question=diff*ROUTES/100,
                set_change_pp=diff, set_change_lo=lo, set_change_hi=hi,
                fewer_flips=sum(x < 0 for b in flips for x in b),
                more_flips=sum(x > 0 for b in flips for x in b))


def recompute(trials, batches):
    """Compute speed using sums of matched times. Exclude free answers and gate probes."""
    summary, pairs, blocks = [], [], {}
    for split in SIZES:
        blocks[split] = {arm: sorted((r for r in trials if r["split"] == split and r["arm"] == arm),
                                     key=lambda t: (t["batch"], t["position"])) for arm in ARMS}
    for split in (*SIZES, "all"):
        groups = [s for s in SIZES if s == split or split == "all"]
        groups = [s for s in groups if blocks[s]["native"]]
        if not groups:
            continue
        def rows(arm):
            return [r for s in groups for r in blocks[s][arm]]
        def times(arm):
            return sorted((b for b in batches if b["arm"] == arm and b["split"] in groups),
                          key=lambda r: (r["split"], r["batch"]))
        base, ref = rows("native"), times("native")
        n = len(base)
        for arm in ARMS:
            tested, bs = rows(arm), times(arm)
            def score(k):
                return sum(q[k] for q in tested)
            def total(k, data=bs):
                return math.fsum(b[k] for b in data)
            def saving(k):
                return 100 * (1 - total(k) / total(k, ref))
            def elapsed(b):
                return b["prefill_s"] + b["decode_s"]
            def change(k):
                return 100 * (total(k, ref) / total(k) - 1)
            pre, dec = total("prefill_s"), total("decode_s")
            joint = pre + dec
            gains = sum(x["correct"] > y["correct"] for x, y in zip(tested, base, strict=True))
            losses = sum(x["correct"] < y["correct"] for x, y in zip(tested, base, strict=True))
            assert score("correct") == sum(y["correct"] for y in base) + gains - losses
            summary.append(dict(
                split=split, arm=arm, questions=n, batches=len(bs), correct=score("correct"),
                accuracy_pct=100*score("correct")/n, format_valid=score("format_valid"),
                leading_valid=score("leading_valid"), leading_correct=score("leading_correct"),
                leading_accuracy_pct=100*score("leading_correct")/n,
                truncated=n-score("stopped"), identical=score("same_tokens"), same_first=score("same_first"),
                same_logits=int(total("logits_equal")), gains=gains, losses=losses,
                router_observations=ROUTES*n, flips=score("flips"), set_changed_pct=100*score("flips")/(ROUTES*n),
                slots_lost=score("slots_lost"), slots_kept_pct=100*(1-score("slots_lost")/(8*ROUTES*n)),
                top1_flips=score("top1_flips"), top1_changed_pct=100*score("top1_flips")/(ROUTES*n),
                mean_weight_tv=total("tv_sum")/(ROUTES*n), start_pct=saving("start_bytes"),
                end_pct=saving("end_bytes"), cache_mib=total("start_bytes")/len(bs)/2**20,
                end_mib=total("end_bytes")/len(bs)/2**20,
                peak_gib=max(max(b["peak_pre_bytes"], b["peak_decode_bytes"]) for b in bs)/2**30,
                prefill_s=pre, decode_s=dec, total_s=joint, decode_tps=4*n/dec,
                total_questions_s=n/joint, decode_pct=change("decode_s"), prefill_pct=change("prefill_s"),
                total_pct=100*((total("prefill_s", ref)+total("decode_s", ref))/joint-1),
                faster=sum(elapsed(x) < elapsed(y) for x, y in zip(bs, ref, strict=True))))
        for a, b in [*((x, "native") for x in ARMS[1:]),
                     *(("guided", x) for x in ("fixed", *RANDOM, "random_mean")),
                     ("fixed", "random_mean")]:
            pairs.append(contrast(split, a, b, [blocks[g] for g in groups]))
    return {"summary": summary, "pairs": pairs}


def verify(folder, partial=False):
    trials, batches, layers = [load(folder, key) for key in HEADERS]
    count = validate(trials, batches, layers, partial)
    env = json.loads((folder / "independent_environment.json").read_text())
    assert env["model_revision"] == REVISION and env["protected"] == protected()
    assert env["questions_checked"] == count and env["complete"] is (not partial)
    assert env["gpu"].startswith("NVIDIA RTX PRO 6000 Blackwell")
    assert env["reader"] == "int8read.decode" and env["packer"] == "int8pack.pack"
    assert env["conditioning_tokens"] == 2 and env["forced_steps"] == 4 and env["max_answer_tokens"] == 12
    assert {k: v["count"] for k, v in env["datasets"].items()} == SIZES
    assert all(0 <= r["max_error"] <= .02 for r in env["tests"])
    for name, result in recompute(trials, batches).items():
        recorded = load(folder, name)
        for x, y in zip(recorded, result, strict=True):
            assert x.keys() == y.keys()
            for k, v in y.items():
                if isinstance(v, float):
                    assert math.isclose(x[k], v, rel_tol=1e-11, abs_tol=1e-12), (name, k)
                else:
                    assert x[k] == v, (name, k)
    return count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    count = verify(args.folder)
    print(f"Verified {count:,} questions across six arms, with paired statistics and timing.")
