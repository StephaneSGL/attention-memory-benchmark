"""Check the prompt digests with local tokenizer files. No weights are needed."""
import csv
import hashlib
import json
from pathlib import Path
import re
import sys

from transformers import AutoTokenizer

from calibration import samples
from expand import expand
from longcases import cases, filler

ROOT = Path(__file__).resolve().parents[1]
WIDTHS = (8192, 32736)
POOL = 33000
MARKER = "AnomalousSeparatorMarker357"


def compact(value):
    return json.dumps(value, separators=(",", ":")).encode()


def pieces(tok, tag, case):
    # Each complete inserted inventory record already includes its newline.
    segments = (case["begin"], case["middle"][1:], case["end"][1:])
    ids = encode(tok, tag, MARKER.join(segments))
    marker = tok.encode(MARKER, add_special_tokens=False)
    n = len(marker)
    a, b = [i for i in range(len(ids)) if ids[i:i+n] == marker]
    parts = [ids[:a], ids[a+n:b], ids[b+n:]]
    assert sum(parts, []) == encode(tok, tag, "".join(segments))
    newline, = tok.encode("\n", add_special_tokens=False)
    assert parts[0][-1] == parts[1][-1] == newline
    return parts


def verify(tok, tag, cases_, width, rows):
    for case, ids in zip(cases_, rows, strict=True):
        assert len(ids) == width
        rendered = tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        start = rendered.index(case["begin"])
        stop = rendered.index(case["end"]) + len(case["end"])
        body = rendered[start:stop]
        assert case["middle"] in body and MARKER not in body
        assert encode(tok, tag, body) == ids
        lines = body.splitlines()
        assert lines[-2:] == case["end"].splitlines()[-2:]
        keys = [re.fullmatch(r"Station ([A-Z]{3}-\d{2}) \| lot \d{6} \| stock \d{6}", line)[1]
                for line in lines[1:-2]]
        assert len(keys) == len(set(keys))
        answer = tok.encode(str(case["answer"]), add_special_tokens=False)
        assert len(answer) >= 2


def encode(tok, tag, question):
    msgs = [{"role": "user", "content": question}]
    if tag in ("m24", "l70"):
        msgs.insert(0, {"role": "system", "content": "Réponds aux questions en respectant le format demandé."})
    kwargs = {"enable_thinking": False} if tag in ("q32", "q30") else {}
    ids = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True,
                                  date_string="18 Dec 2026", **kwargs)
    return list(ids if isinstance(ids, list) else ids["input_ids"])


def digest(value):
    return hashlib.sha256(compact(value)).hexdigest()


def main(folder):
    envs = json.loads((ROOT / "annexes/4-environment.json").read_text())
    hashes = json.loads((ROOT / "annexes/5-6-inputs.json").read_text())
    cal = json.loads((ROOT / "annexes/5-6-routing.json").read_text())["calibration"]
    with (ROOT / "data/questions.csv").open(newline="", encoding="utf-8") as stream:
        questions = [r["original_input_fr"] for r in csv.DictReader(stream)
                     if r["split"] == "validation"]
    source = filler()
    probes = cases()
    for tag in ("q32", "m24", "l70", "q30"):
        tok = AutoTokenizer.from_pretrained(
            folder / tag, local_files_only=True,
            **({"fix_mistral_regex": True} if tag == "m24" else {}))
        short = [encode(tok, tag, question) for question in questions]
        assert digest(short) == envs[tag]["input_sha256"]
        if tag == "q30":
            assert [digest(rows) for _, rows in samples(tok)] == cal["sha"]
        log = tok.encode(source, add_special_tokens=False, verbose=False)
        assert len(log) >= POOL
        record = {"filler": log[:POOL], "pieces": [pieces(tok, tag, case) for case in probes]}
        for width in WIDTHS:
            rows = expand(record, width)
            assert len(rows) == len(probes) == 8
            verify(tok, tag, probes, width, rows)
            assert digest(rows) == hashes["long_sha256"][tag][str(width)]
        print(tag, "verified short, 8192 and 32736 inputs")


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) != 2:
        raise SystemExit("Usage: python -B methods/check_inputs.py TOKENIZER_DIRECTORY")
    main(Path(sys.argv[1]))
