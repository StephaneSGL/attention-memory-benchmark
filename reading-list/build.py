"""Rebuild both five-page reading lists with the paper's Typst environment.

Run python3 reading-list/build.py at the root of the collection after updating
index.json. Each row has a title, a short category and two public links.
"""
from pathlib import Path
import json
import subprocess
import tempfile

import typst


HERE = Path(__file__).resolve().parent
items = json.loads((HERE / "index.json").read_text(encoding="utf-8"))
links = [row[mode] for row in items for mode in ("white", "black")]
if len(links) != len(set(links)) or any(not u.startswith("https://") for u in links):
    raise ValueError("Check for duplicate or invalid links")

with tempfile.TemporaryDirectory(dir=HERE) as folder:
    texts = []
    for theme, name in (("white", "index.pdf"), ("black", "index-black.pdf")):
        pdf, warnings = typst.compile_with_warnings(
            str(HERE / "index.typ"), root=str(HERE.parent), sys_inputs={"theme": theme},
            timestamp=1797724800
        )
        if warnings:
            raise ValueError(warnings)
        path = Path(folder) / name
        path.write_bytes(pdf)
        rows = subprocess.check_output(["pdfinfo", "-url", path], text=True).splitlines()
        found = [row.split()[-1] for row in rows[1:] if row.strip()]
        if sorted(found) != sorted(links):
            raise ValueError(f"{name} has missing or repeated links")
        texts.append(subprocess.check_output(["pdftotext", "-layout", path, "-"]))
    if not texts[0] or texts[0] != texts[1]:
        raise ValueError("Check the two layouts")
    for path in Path(folder).glob("*.pdf"):
        path.replace(HERE / path.name)
print(f"Verified both reading lists and {len(links)} links per edition.")
