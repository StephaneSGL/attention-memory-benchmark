"""Reproduce the eight inventory probes at 128 Ki tokens and score a counting task."""
from expand import expand
from longcases import cases, filler
from questions import encode


WIDTH = 131072
_MARKER = "AnomalousSeparatorMarker357"
_EXPECTED = tuple(f"{i:04d}" for i in range(1, 2001))
_SOLUTION = "\n".join(_EXPECTED)


def _counting():
    return dict(
        id="sequence-1", category="sequence", answer=None,
        begin="La consigne figure après le registre.\nDébut du registre des stations\n",
        middle="\nSuite du registre des stations\n",
        end=("\nFin du registre. Ignore les données des stations. "
             "Écris tous les entiers de 0001 à 2000 inclus dans l'ordre croissant, "
             "un par ligne, sans en sauter. Chaque ligne doit contenir exactement "
             "quatre chiffres, avec des zéros à gauche si nécessaire. "
             "Commence directement par 0001. N'ajoute aucun titre, commentaire, "
             "bloc de code ou point de suspension."))


def _pieces(tok, case):
    # Each inserted row supplies its own trailing newline. Preserve the native
    # chat prefix and generation suffix on the outer two pieces.
    segments = (case["begin"], case["middle"][1:], case["end"][1:])
    ids = encode(tok, "q30", _MARKER.join(segments))
    marker = tok.encode(_MARKER, add_special_tokens=False)
    n = len(marker)
    a, b = [i for i in range(len(ids)) if ids[i:i+n] == marker]
    parts = [ids[:a], ids[a+n:b], ids[b+n:]]
    assert sum(parts, []) == encode(tok, "q30", "".join(segments))
    return parts


def build(tok):
    probes = cases() + [_counting()]
    log = tok.encode(filler(), add_special_tokens=False, verbose=False)
    rows = expand(dict(filler=log, pieces=[_pieces(tok, c) for c in probes]), WIDTH)
    return [dict(id=c["id"], ids=row, answer=c["answer"], category=c["category"])
            for c, row in zip(probes, rows, strict=True)]


def grade(text):
    """Score raw generated text. Only a valid unfinished last line is exempt.

    All line comparisons use the expected absolute position, even after errors.
    A trailing newline is optional. No whitespace or commentary is stripped.
    """
    lines = text.split("\n")
    i = len(lines) - 1
    partial = 0
    if not lines[-1]:
        lines.pop()
    elif i < len(_EXPECTED) and len(lines[-1]) < 4 and _EXPECTED[i].startswith(lines[-1]):
        partial = len(lines.pop())
    ok = [j < len(_EXPECTED) and line == _EXPECTED[j] for j, line in enumerate(lines)]
    return dict(lines=len(lines), matching_lines=sum(ok),
                prefix_lines=ok.index(False) if False in ok else len(ok),
                suffix_lines=ok[::-1].index(False) if False in ok else len(ok),
                partial_chars=partial,
                valid_prefix=int(bool(text) and (_SOLUTION + "\n").startswith(text)),
                complete=int(text in (_SOLUTION, _SOLUTION + "\n")))
