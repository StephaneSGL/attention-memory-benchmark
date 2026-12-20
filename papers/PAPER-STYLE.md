# Research papers

Both editions use the same manuscript. The standard PDF has white pages. Its companion ends in `-black.pdf` and uses true black pages. Each embeds its typefaces, so readers can open either file on a computer or phone without installing fonts. If a reader inverts PDF colors automatically, turn that option off to see the intended colors.

## Writing a paper

Keep the manuscript beside `style.typ` and `build_editions.py`. Each source has its own filename. Keep the date, authorship, affiliations and any identification relevant to that study. Use a short running title on page two and later. Reserve identifiers and publication marks for papers that have actually received them.

```typst
#import "style.typ": *
#show: paper.with(
  title: [Title of the paper],
  short: [Running title],
  author: "Author",
  info: [Publication date],
  abstract: [State the question, method, main measured result and its limits.],
)

= Introduction
Write the first paragraph here.

== Method
Describe the comparison and its unit of analysis.
```

Set `lang: "fr"` in the same call for a French manuscript. The theme is selected only at build time.

## Typesetting and figures

The layout follows the typography and proportions of [LARK, arXiv 2611.02028v1](https://arxiv.org/abs/2611.02028v1). The US Letter page has a 486 pt text area with two 234 pt columns and an 18 pt gutter. The title sits between rules and the abstract spans both columns. The body uses Nimbus Roman at 9.963 pt. The mathematical font is New Computer Modern Math. Liberation Sans labels the diagrams.

- Keep text selectable. Use vector strokes, short labels, arrowheads and lightly tinted groups for diagrams. Use dashed outlines only for meaningful boundaries. Distinguish series by a marker, position or direct label as well as color.
- Draw the same geometry from the same measurements for both editions. Use the colors in `style.typ` for text, outlines, panels and data. A wide figure uses `scope: "parent"` and `placement: top`. Put its numbered caption below it.
- Label tables above the header. Use horizontal rules, right-aligned measurements, explicit units and the precision of the reported data. Keep equation numbers and references consistent.
- For a layout revision, preserve the claims, limitations, dataset, citations and authorship. Record any new explanatory figure separately from the original observations.

## Build and verification

The reference build uses Python 3.12 with the `typst==0.15.2` Python distribution, URW Base 35 Nimbus Roman, Liberation Sans, DejaVu Sans Mono and Poppler utilities. The compiler provides the math font. From the paper directory run

```sh
python3 build_editions.py --check
```

This compiles every adjacent manuscript that uses the example's show rule. The check compares the text and pagination and checks that the PDF fonts are embedded. If the check fails, the script leaves earlier PDFs in place. Before publishing, render both editions, inspect every page and check numerical tables, source links and cross-references. Retain the original PDF URL, link both editions and refresh the repository's checksums. Historical releases keep their original files.
