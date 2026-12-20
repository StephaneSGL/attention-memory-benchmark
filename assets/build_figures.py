"""Rebuild both editions of the seven benchmark figures from the public tables.

Use Python 3.12 with typst==0.15.2, Nimbus Roman and Liberation Sans.
Run python3 assets/build_figures.py or use --check to compare without writing.
"""
import argparse
import csv
import json
from pathlib import Path

import typst

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MODELS = ("q32", "m24", "l70", "q30")


def rows(file):
    with (ROOT / "data" / file).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def measurements():
    scores = [r for r in rows("scores.csv") if r["campaign"] == "3"]

    def counts(arm):
        trials = [r for r in scores if r["arm"] == arm]
        assert len(trials) == 4 and sum(int(r["n"]) for r in trials) == 256
        return [sum(int(r[field]) for r in trials) for field in ("lost", "won", "correct")]

    pairs = [counts(arm) for arm in ("alternate", "R058", "R059", "alt5", "R058x5", "R059x5")]
    assert counts("native")[2] == 138
    assert all(138 - lost + won == total for lost, won, total in pairs)

    comparison = {r["model"]: r for r in rows("cache_comparison.csv") if r["layers"] == "5"}
    compact = [[float(comparison[m][k]) for k in ("whole_cache_pct", "live_vs_native_mib",
                                                 "combined_pct_vs_native")] for m in MODELS]
    tests = {(r["model"], r["arm"]): r for r in rows("cache_studies.csv")
             if r["campaign"] == "5" and r["context"] == "32736"}
    packed = []
    for model in MODELS:
        base, trial = tests[model, "native"], tests[model, "packed"]
        assert base["questions"] == trial["questions"] == "8"
        assert round(float(trial["start_pct"]), 2) == 49.76
        packed.append([float(base["peak_gib"]), float(trial["peak_gib"]),
                       int(base["correct"]), int(trial["correct"]), float(trial["total_pct"])])

    calibration = json.loads((ROOT / "annexes/5-6-routing.json").read_text())["calibration"]
    flips = calibration["routes"]["set_flips"]
    assert len(flips) == 48 and calibration["routes"]["observations"] == 192
    assert len(calibration["fixed"]) == len(calibration["keep"]) == 8

    comparisons = {(r["split"], r["reference"]): r for r in rows("independent_pairs.csv")
                   if r["arm"] == "guided"}
    effects = [[float(comparisons[split, ref][field]) for field in
                ("set_change_pp", "set_change_lo", "set_change_hi")]
               for split in ("arc", "gsm", "all") for ref in ("fixed", "random_mean")]

    sequence = [r for r in rows("8-sequence.csv") if r["arm"] == "guided"]
    saved = [[0, float(sequence[0]["prefill_saved_pct"])]]
    saved.extend([int(r["appends"]), float(r["kv_saved_pct"])] for r in sequence)
    assert [t for t, _ in saved] == list(range(0, 4097, 256))
    for t, value in saved:
        assert abs(value - 100 * (40320 * 131072 - 4) / (98304 * (131072 + t))) < 1e-10

    summary = json.loads((ROOT / "studies/15/summary.json").read_text())
    sizes = [summary["geometry"][k]["bpt"] for k in ("native", "fixed")]
    accuracy = [[summary[k]["delta_pp"], *summary[k]["interval_pp"]] for k in ("short", "packet")]
    assert [summary[k][field] for k in ("short", "packet")
            for field in ("n", "n_docs")] == [4883, 1389, 640, 160]
    assert all(lo <= value <= hi for value, lo, hi in effects + accuracy)
    return {
        "paired-results": pairs,
        "physical-cache": compact,
        "32k-results": packed,
        "router-sensitivity": [flips, calibration["keep"], calibration["fixed"]],
        "routing-effect": effects,
        "long-storage": saved,
        "study-15": [sizes, accuracy],
    }


def render():
    fonts = typst.Fonts()
    images = {}
    for name, points in measurements().items():
        for theme in ("white", "black"):
            inputs = {"theme": theme, "chart": name, "points": json.dumps(points)}
            png, warnings = typst.compile_with_warnings(
                HERE / "figures.typ", root=ROOT, font_paths=fonts, sys_inputs=inputs, format="png", ppi=288
            )
            if warnings:
                raise RuntimeError("\n".join(w.diagnostic for w in warnings))
            if isinstance(png, list):
                png, = png
            filename = name + ("-black" if theme == "black" else "") + ".png"
            images[filename] = png
    return images


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true", help="verify the checked-in PNG files")
    args = cli.parse_args()
    for filename, image in render().items():
        path = HERE / filename
        if args.check:
            if path.read_bytes() != image:
                raise SystemExit(f"Figure differs: {filename}")
        else:
            path.write_bytes(image)
        print(filename)
