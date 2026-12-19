"""Offline check with the pinned tokenizer. No model or GPU required."""
from hashlib import sha256
import json
from pathlib import Path
import re
import unittest

from contexts import _counting, build, grade
from longcases import cases, filler
from questions import encode


_HASHES = {
    "far-1": "90ec2eae4007b58ade746b61f3599ccb729076b891ef128cb84085f45e6dbe9f",
    "far-2": "bffc7c69847c2c30bc6cf5a44bbafd8758213234e00158d93f7ec29ff4971d30",
    "middle-1": "12918b860a76f2e9124e085dd099e5a82ad478fb0807a5d1d6cc856adc6a330c",
    "middle-2": "4151b359ba5e3648b1223d3aa6cc8c09694d88d40abcbec7d0751fd5f8596101",
    "combine-1": "8baf606c1eccc4af92adbbb8d7c5dab5c95f3c45bbbc54255ea2243bd5d3b7c7",
    "combine-2": "57c8c842d642ab55e071d8925b834388e57127b496adefd3bdd44655355f98ad",
    "local-1": "d906cfab3e6820146b63605a0c5b9045f366d1efeaeb4034ca88362f34e43aed",
    "local-2": "5a8d002180b1d258af14c9bf63da100028485116a2ee503f1b05192d03d22fe8",
    "sequence-1": "cb8992f5fe037d154200377817febd8c9b9e0d0457d3b9be45ab5f1cb46ebd57",
}


def _digest(ids):
    return sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


class TestContexts(unittest.TestCase):
    def test_prompts(self):
        from transformers import AutoTokenizer
        location = Path(__import__("os").environ["QWEN_TOKENIZER"])
        tok = AutoTokenizer.from_pretrained(location, local_files_only=True)
        probes = build(tok)
        self.assertEqual([p["id"] for p in probes], list(_HASHES))
        pool = set(filler().splitlines())
        self.assertEqual(len(pool), 7200)
        for p, original in zip(probes, cases() + [_counting()], strict=True):
            with self.subTest(case=p["id"]):
                ids = p["ids"]
                self.assertEqual(len(ids), 131072)
                self.assertEqual(_digest(ids), _HASHES[p["id"]])
                self.assertEqual(set(p), {"id", "category", "answer", "ids"})
                for key in ("id", "category", "answer"):
                    self.assertEqual(p[key], original[key])
                rendered = tok.decode(ids, skip_special_tokens=False,
                                      clean_up_tokenization_spaces=False)
                start = rendered.index(original["begin"])
                stop = rendered.index(original["end"]) + len(original["end"])
                body = rendered[start:stop]
                self.assertTrue(encode(tok, "q30", body) == ids)
                self.assertIn(original["middle"], tok.decode(ids[65408:65664]))
                interior = body[len(original["begin"]):-len(original["end"])]
                halves = interior.split(original["middle"])
                self.assertEqual(len(halves), 2)
                for half in halves:
                    records = half.splitlines()
                    self.assertGreater(len(records), 2500)
                    self.assertTrue(set(records) <= pool)
                keys = re.findall(r"^Station ([A-Z]{3}-\d{2}) ", body, re.MULTILINE)
                self.assertEqual(len(keys), len(set(keys)))
        target = "\n".join(f"{n:04d}" for n in range(1, 2001))
        tokens = tok.encode(target, add_special_tokens=False)
        self.assertEqual(len(tokens), 9999)
        for n in (256, 1024, 4096):
            score = grade(tok.decode(tokens[:n]))
            self.assertEqual(score["valid_prefix"], 1)
            self.assertEqual(score["prefix_lines"], (n+1)//5)
            self.assertEqual(score["complete"], 0)
        print("SHA-256 of all prompt IDs", _digest([p["ids"] for p in probes]))

    def test_grade(self):
        self.assertEqual(grade("")["valid_prefix"], 0)
        self.assertEqual(grade("0001\n0002\n00"), dict(
            lines=2, matching_lines=2, prefix_lines=2, suffix_lines=2,
            partial_chars=2, valid_prefix=1, complete=0))
        self.assertEqual(grade("0001\n0001\n0003\n0004\n"), dict(
            lines=4, matching_lines=3, prefix_lines=1, suffix_lines=2,
            partial_chars=0, valid_prefix=0, complete=0))
        for bad in (" 0001", "0001\n1", "0001\n\n", "0001\r\n", "0001\n0003", "00010"):
            self.assertEqual(grade(bad)["valid_prefix"], 0)
        target = "\n".join(f"{n:04d}" for n in range(1, 2001))
        for ending in ("", "\n"):
            self.assertEqual(grade(target + ending)["complete"], 1)
        self.assertEqual(grade(target + "\n2001")["complete"], 0)


if __name__ == "__main__":
    unittest.main()
