# Research paper editions

Use `papers/style.typ` for new papers and revisions. The template sets Nimbus Roman, a ruled small-cap title, a full-width abstract and two justified columns on US Letter paper. Keep vector figures and their captions legible in both themes. Follow `papers/PAPER-STYLE.md` for the source format.

Build both PDFs from the same manuscript with `python3 papers/build_editions.py --check`. Preserve the existing white PDF path and append `-black` before the extension for the black edition. Inspect the pages, retain source links and attributions, update the reading links for both editions, and regenerate SHA256SUMS. A change to the layout must preserve all findings and limitations.
