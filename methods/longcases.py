"""Eight original French inventory probes for paired long-context evaluation.

Tokenize the neutral log once without special tokens. Insert disjoint slices
between begin and middle, then middle and end. Keep the question intact.
Use the same slices and complete prompt IDs in both arms of a comparison.
"""
from hashlib import sha256

_HEADER = (
    "Voici le registre des stations. Chaque station a une seule fiche. "
    "Le lot est un identifiant. Le stock est un nombre de pièces.\n"
)
_FORMAT = "\nRéponds uniquement par l'entier en chiffres, sans unité ni explication."


def _record(key, lot, stock):
    return f"Station {key} | lot {lot} | stock {stock}\n"


def filler():
    """ASCII-only records, with a unique three-letter and two-digit key per line."""
    records = []
    for i in range(7200):
        h = sha256(f"registre-2026-{i}".encode("ascii")).digest()
        # A step coprime to 26**3 permutes three-letter station names.
        n = (i * 7919) % (26 ** 3)
        letters = "".join(chr(65 + n // k % 26) for k in (676, 26, 1))
        key = f"{letters}-{10 + h[0] % 80}"
        lot = 100000 + int.from_bytes(h[1:5], "big") % 900000
        stock = 100000 + int.from_bytes(h[5:9], "big") % 900000
        records.append(_record(key, lot, stock))
    return "".join(records)


def cases():
    """Two probes per family. Six-digit answers test more than the first token."""
    # Suffixes 90 through 99 never occur in filler. Related station names
    # appear as distractors before, between and after the inserted log slices.
    def item(name, category, answer, first, center, last, question):
        def rows(lines):
            return "".join(_record(*line) for line in lines)

        return dict(id=name, category=category, answer=answer,
                    begin=_HEADER + rows(first),
                    middle="\n" + rows(center),
                    end="\n" + rows(last) + question + _FORMAT)

    return [
        item("far-1", "far", 624893,
             [("LIN-93", 169573, 310267), ("LIN-92", 624893, 453218)],
             [("LIM-92", 420316, 853429)],
             [("LIS-92", 378642, 970628)],
             "Quel est le numéro de lot de la station LIN-92 ?"),
        item("far-2", "far", 916574,
             [("ORV-94", 341927, 916574), ("ORV-95", 754323, 905418)],
             [("ORY-94", 613882, 249006)],
             [("ORF-94", 904726, 332651)],
             "Combien de pièces la station ORV-94 a-t-elle en stock ?"),
        item("middle-1", "middle", 482637,
             [("BAS-90", 395424, 253491)],
             [("BAL-90", 482637, 107831), ("BAL-96", 379266, 905374)],
             [("BAM-90", 174318, 457693)],
             "Quel est le numéro de lot de la station BAL-90 ?"),
        item("middle-2", "middle", 267849,
             [("NER-98", 972535, 205348)],
             [("NET-99", 116220, 674428), ("NET-98", 553591, 267849)],
             [("NEZ-98", 272190, 683523)],
             "Combien de pièces la station NET-98 a-t-elle en stock ?"),
        item("combine-1", "combine", 214370 + 312508,
             [("RIM-91", 453140, 214370), ("RIN-91", 727042, 239160)],
             [("VOL-97", 641520, 425380), ("VOL-96", 385816, 312508)],
             [("RIM-90", 442068, 693239)],
             "Combien de pièces les stations RIM-91 et VOL-96 ont-elles en stock au total ?"),
        item("combine-2", "combine", 868945 - 323621,
             [("ARC-98", 542239, 755114), ("ARC-99", 995419, 868945)],
             [("PIN-93", 166271, 323621), ("PIL-93", 372882, 107522)],
             [("PIN-95", 288333, 327931)],
             "Combien de pièces la station ARC-99 a-t-elle en stock de plus que la station PIN-93 ?"),
        item("local-1", "local", 761942,
             [("CRI-97", 286039, 162799)],
             [("CRE-97", 455735, 736724)],
             [("CRU-97", 761942, 271236), ("CRU-92", 548264, 646634)],
             "Quel est le numéro de lot de la station CRU-97 ?"),
        item("local-2", "local", 315240 + 421609,
             [("SAL-94", 883428, 369118)],
             [("MER-97", 498375, 508591)],
             [("SAL-95", 296453, 315240), ("MER-96", 614372, 421609)],
             "Combien de pièces les stations SAL-95 et MER-96 ont-elles en stock au total ?"),
    ]
