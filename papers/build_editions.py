"""Build the paired PDFs from the adjacent Typst manuscripts. Python 3.10+."""
from pathlib import Path
import argparse
import os
import subprocess
import shutil
import tempfile
import typst


def compile_pair(src, target, check):
    bodies = []
    for theme, suffix in (("white", ""), ("black", "-black")):
        name = src.stem + suffix + ".pdf"
        pdf, warnings = typst.compile_with_warnings(
            str(src), sys_inputs={"theme": theme}, timestamp=1797724800
        )
        if warnings:
            raise RuntimeError(f"{src.name}: {warnings}")
        path = target / name
        path.write_bytes(pdf)
        if check:
            bodies.append(subprocess.check_output(["pdftotext", "-layout", path, "-"]))
            fonts = subprocess.check_output(["pdffonts", path], text=True).splitlines()[2:]
            if not any("NimbusRoman" in row for row in fonts) or any(
                "yes yes yes" not in row for row in fonts
            ):
                raise ValueError(f"{name}: check fonts")
    if check and (not bodies[0].strip() or bodies[0] != bodies[1]):
        raise ValueError(f"{src.name}: the editions have different text or pagination")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="compare both PDFs with Poppler")
    args = parser.parse_args()
    folder = Path(__file__).resolve().parent
    sources = sorted(p for p in folder.glob("*.typ")
                     if "#show: paper.with(" in p.read_text(encoding="utf-8"))
    if not sources or any(p.stem.endswith("-black") for p in sources):
        parser.error("Use a manuscript name without the reserved -black suffix.")
    if args.check and not all(shutil.which(exe) for exe in ("pdftotext", "pdffonts")):
        parser.error("Install Poppler utilities for --check.")
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        for src in sources:
            compile_pair(src, Path(temp), args.check)
        for pdf in sorted(Path(temp).glob("*.pdf")):
            os.replace(pdf, folder / pdf.name)
    print(f"Built {len(sources)} manuscripts in both editions.")


if __name__ == "__main__":
    main()
