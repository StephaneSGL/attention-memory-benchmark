"""Offline checks for longcases.py. No tokenizer, model or GPU required."""
import re
import unittest
from collections import Counter

from longcases import cases, filler

KEY = r"[A-Z]{3}-\d{2}"
RECORD = re.compile(rf"^Station ({KEY}) \| lot (\d{{6}}) \| stock (\d{{6}})$", re.M)


class ProbeTests(unittest.TestCase):
    def test_log(self):
        text = filler()
        self.assertEqual(text, filler())
        self.assertTrue(text.isascii())
        self.assertGreater(len(text.split()), 30000)
        rows = RECORD.findall(text)
        self.assertEqual(len(rows), len(text.splitlines()))
        self.assertEqual(len({key for key, _, _ in rows}), len(rows))
        self.assertTrue(all(int(key[-2:]) < 90 for key, _, _ in rows))
        for probe in cases():
            self.assertNotIn(str(probe["answer"]), text)

    def test_questions(self):
        probes = cases()
        self.assertEqual(probes, cases())
        self.assertEqual(len({p["id"] for p in probes}), 8)
        self.assertEqual(Counter(p["category"] for p in probes),
                         dict(far=2, middle=2, combine=2, local=2))
        for p in probes:
            with self.subTest(probe=p["id"]):
                self.assertEqual(set(p), {"id", "category", "answer", "begin", "middle", "end"})
                self.assertIs(type(p["answer"]), int)
                self.assertEqual(len(str(p["answer"])), 6)
                self.assertTrue(p["begin"].endswith("\n"))
                self.assertTrue(p["middle"].startswith("\n") and p["middle"].endswith("\n"))
                self.assertTrue(p["end"].startswith("\n"))
                index = {}
                for part in ("begin", "middle", "end"):
                    for key, lot, stock in RECORD.findall(p[part]):
                        self.assertGreaterEqual(int(key[-2:]), 90)
                        self.assertNotIn(key, index)
                        index[key] = (part, int(lot), int(stock))
                q, instruction = p["end"].splitlines()[-2:]
                self.assertTrue(q.endswith("?"))
                self.assertIn("entier en chiffres", instruction)
                values = [index[key] for key in re.findall(KEY, q)]
                positions = [part for part, _, _ in values]
                expected = dict(far=["begin"], middle=["middle"], combine=["begin", "middle"],
                                local=["end"] * len(values))
                self.assertEqual(positions, expected[p["category"]])
                if "numéro de lot" in q:
                    self.assertEqual(len(values), 1)
                    result = values[0][1]
                elif "au total" in q:
                    self.assertEqual(len(values), 2)
                    result = sum(stock for _, _, stock in values)
                elif "de plus que" in q:
                    self.assertEqual(len(values), 2)
                    result = values[0][2] - values[1][2]
                else:
                    self.assertEqual(len(values), 1)
                    self.assertIn("en stock", q)
                    result = values[0][2]
                self.assertEqual(result, p["answer"])


if __name__ == "__main__":
    unittest.main()
