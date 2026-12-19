"""Reconstruct fixed-width prompts using complete tokenized inventory rows."""


def expand(record, width):
    filler = record["filler"]
    pieces = record["pieces"]
    newline = pieces[0][0][-1]
    # Keep the first line at offset zero. For each additional line, bit j
    # records whether a subset of the lines so far has length j.
    cuts = [0] + [i + 1 for i, t in enumerate(filler) if t == newline]
    reach = [0, 1 << cuts[1]]
    for a, b in zip(cuts[1:], cuts[2:]):
        reach.append(reach[-1] | (reach[-1] << (b - a)))

    rows = []
    for begin, middle, end in pieces:
        assert begin[-1] == middle[-1] == newline
        n = width - len(begin) - len(middle) - len(end)
        if n <= 0 or not (reach[-1] >> n) & 1:
            raise ValueError(f"No set of whole records meets the token budget {n}")
        # Prefer the earliest available lines. Restore their original order.
        keep = []
        for i in range(len(cuts) - 1, 0, -1):
            if (reach[i - 1] >> n) & 1:
                continue
            a, b = cuts[i - 1], cuts[i]
            keep.append((a, b))
            n -= b - a
            if n == 0:
                break
        assert n == 0 and keep[-1][0] == 0
        row = list(begin)
        inserted = False
        for a, b in reversed(keep):
            if not inserted and 2 * len(row) + (b - a) + len(middle) >= width:
                row.extend(middle)
                inserted = True
            row.extend(filler[a:b])
        row.extend(end)
        assert inserted and len(row) == width
        rows.append(row)
    return rows
