"""Audit the two public 131,072-token tables and print a JSON summary.

Checks cover the published scores, digests, storage arithmetic and timings.
Independent rescoring of arbitrary outputs requires the original generations.
"""
import argparse
import csv
import hashlib
import itertools
import json
import math
import re
from pathlib import Path

ARMS = ('native', 'guided', 'fixed')
ORDERS = list(itertools.permutations(ARMS))
CASES = ('far-1', 'far-2', 'middle-1', 'middle-2', 'combine-1', 'combine-2', 'local-1', 'local-2')
WIDTH = 131072
WEIGHTS = 61064245248
TARGET = ''.join(f'{i:04d}\n' for i in range(1, 2001))
LABELS = {'case', 'arm', 'output_ids_sha256', 'output_text_sha256'}
FLOATS = {'prefill_s', 'prefill_saved_pct', 'decode_s', 'total_s', 'decode_appends_s',
          'overall_appends_s', 'kv_saved_pct'}
INTS = set('''order input_tokens prefill_kv_bytes prefill_allocated_bytes prefill_peak_bytes
    appends kv_bytes bf16_bytes int8_bytes scale_bytes metadata_bytes allocated_bytes
    interval_peak_bytes peak_bytes free_tokens eos'''.split())
QUALITY = '''forced_after_eos lines matching_lines prefix_lines suffix_lines partial_chars
    valid_prefix complete target_prefix_chars target_prefix_tokens'''.split()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path, sequence):
    numeric = FLOATS | ({'interval_s'} if sequence else set())
    integers = INTS | (set(QUALITY) if sequence else {'correct'})
    fields = LABELS | numeric | integers
    index = {}
    with path.open(encoding='utf-8', newline='') as f:
        reader = csv.DictReader(f, strict=True)
        require(set(reader.fieldnames or []) == fields and len(reader.fieldnames) == len(fields),
                f'Unexpected columns in {path.name}')
        for row in reader:
            location = f'{path.name} line {reader.line_num}'
            require(set(row) == fields and all(row.values()), f'Incomplete row at {location}')
            for field in numeric:
                row[field] = float(row[field])
                require(math.isfinite(row[field]), f'Non-finite {field} at {location}')
            for field in integers:
                require(re.fullmatch('[0-9]+', row[field]), f'Invalid {field} at {location}')
                row[field] = int(row[field])
            for field in ('output_ids_sha256', 'output_text_sha256'):
                require(re.fullmatch('[0-9a-f]{64}', row[field]), f'Invalid digest at {location}')
            key = row['case'], row['arm'], row['appends']
            require(key not in index, f'Duplicate trial at {location}')
            index[key] = row
    return index


def storage(arm, n):
    # Two vectors per KV head. Four heads and 128 elements per vector.
    q = 40 if arm != 'native' else 0
    vectors = 2 * 4 * WIDTH
    return dict(bf16_bytes=2*128*(vectors*(48-q) + 2*4*48*n),
                int8_bytes=128*vectors*q, scale_bytes=2*vectors*q, metadata_bytes=4 if q else 0)


def check_measurements(r, idx, previous=None):
    arm, n = r['arm'], r['appends']
    label = (r['case'], arm, n)
    cur = storage(arm, n)
    pre, end = sum(storage(arm, 0).values()), sum(cur.values())
    require(all(r[k] == v for k, v in cur.items()) and r['prefill_kv_bytes'] == pre
            and r['kv_bytes'] == end, f'KV accounting mismatch for {label}')
    require(r['input_tokens'] == WIDTH and r['order'] == 1+ORDERS[idx % 6].index(arm),
            f'Wrong prompt size or execution order for {label}')
    require(WEIGHTS + pre <= r['prefill_allocated_bytes'] <= r['prefill_peak_bytes']
            and WEIGHTS + end <= r['allocated_bytes'] <= r['interval_peak_bytes'],
            f'Inconsistent allocation for {label}')
    peak = previous['peak_bytes'] if previous else r['prefill_peak_bytes']
    require(r['peak_bytes'] == max(peak, r['interval_peak_bytes']), f'Wrong peak for {label}')
    prefill, decode = r['prefill_s'], r['decode_s']
    require(prefill > 0 and decode > 0, f'Nonpositive time for {label}')
    expected = dict(total_s=prefill+decode, decode_appends_s=n/decode,
                    overall_appends_s=n/(prefill+decode),
                    prefill_saved_pct=100*(1-pre/sum(storage('native', 0).values())),
                    kv_saved_pct=100*(1-end/sum(storage('native', n).values())))
    if idx == 8:
        expected['interval_s'] = decode - (previous['decode_s'] if previous else 0)
        require(expected['interval_s'] > 0 and r['interval_s'] > 0, f'Nonincreasing time for {label}')
    for k, v in expected.items():
        require(math.isclose(r[k], v, rel_tol=1e-12, abs_tol=1e-12), f'Wrong {k} for {label}')
    require(r['eos'] in (0, 1) and r['free_tokens'] > 0, f'Invalid stop flag or length for {label}')


def check_quality(r, previous):
    n, free = r['appends'], r['free_tokens']
    label = (r['arm'], n)
    require(free <= n and r['forced_after_eos'] == n-free, f'Invalid forced length for {label}')
    if previous:
        require(all(r[k] == previous[k] for k in r if k.startswith('prefill_')),
                f'Prefill changed during {label}')
    if previous and previous['eos']:
        frozen = ['free_tokens', 'eos', 'output_ids_sha256', 'output_text_sha256'] + QUALITY[1:]
        require(all(r[k] == previous[k] for k in frozen), f'Free output changed after EOS for {label}')
    else:
        require((n-256 < free <= n) if r['eos'] else free == n, f'Invalid EOS position for {label}')
        if previous:
            require(previous['output_ids_sha256'] != r['output_ids_sha256'],
                    f'Unchanged digest after token appends for {label}')
            earlier = previous['target_prefix_tokens']
            require(r['target_prefix_tokens'] >= earlier and
                    (earlier == previous['free_tokens'] or r['target_prefix_tokens'] == earlier),
                    f'Unstable target token prefix for {label}')
    lines, matching = r['lines'], r['matching_lines']
    first, last = r['prefix_lines'], r['suffix_lines']
    chars = r['target_prefix_chars']
    require(max(first, last) <= matching <= min(lines, 2000) and r['partial_chars'] <= 3,
            f'Invalid line counts for {label}')
    require(r['target_prefix_tokens'] <= free-r['eos'] and chars <= len(TARGET),
            f'Invalid target prefix length for {label}')
    require(r['valid_prefix'] in (0, 1) and r['complete'] in (0, 1), f'Invalid flag for {label}')
    if matching == lines:
        require(first == last == lines, f'Inconsistent matching runs for {label}')
        possible = {5*lines+r['partial_chars']}
        if lines and not r['partial_chars']:
            possible.add(5*lines-1)
        require(chars in possible and r['valid_prefix'] == int(chars > 0),
                f'Invalid character prefix for {label}')
        require(r['output_text_sha256'] == hashlib.sha256(TARGET[:chars].encode()).hexdigest(),
                f'Unexpected text digest for {label}')
    else:
        require(first + last <= matching and not r['valid_prefix'] and 5*first <= chars <= 5*first+4,
                f'Inconsistent mismatches for {label}')
    require(r['complete'] == int(r['valid_prefix'] and chars >= len(TARGET)-1),
            f'Inconsistent completion for {label}')


def totals(rows):
    # Sequence checkpoints are cumulative. Pass only the final row of each trajectory.
    n = sum(r['appends'] for r in rows)
    pre, dec = (sum(r[k] for r in rows) for k in ('prefill_s', 'decode_s'))
    return dict(appends=n, prefill_s=pre, decode_s=dec, total_s=pre+dec,
                decode_appends_s=n/dec, overall_appends_s=n/(pre+dec),
                prefill_kv_bytes=rows[0]['prefill_kv_bytes'], prefill_saved_pct=rows[0]['prefill_saved_pct'],
                final_kv_bytes=rows[-1]['kv_bytes'], final_saved_pct=rows[-1]['kv_saved_pct'],
                peak_bytes=max(r['peak_bytes'] for r in rows))


def paired(rows, baseline):
    pairs = list(zip(rows, baseline))
    return dict(gained=sum(a['correct'] > b['correct'] for a,b in pairs),
                lost=sum(a['correct'] < b['correct'] for a,b in pairs),
                same_outputs=sum(a['output_ids_sha256'] == b['output_ids_sha256'] for a,b in pairs),
                **{f'{k}_wins':sum(a[k+'_s'] < b[k+'_s'] for a,b in pairs)
                   for k in ('prefill', 'decode', 'total')})


def audit(folder):
    inv = read(folder/'8-inventory.csv', False)
    seq = read(folder/'8-sequence.csv', True)
    steps = range(256, 4097, 256)
    require(set(inv) == {(case, arm, 31) for case in CASES for arm in ARMS}, 'Expected 24 matched trials')
    require(set(seq) == {('sequence-1', arm, n) for arm in ARMS for n in steps},
            'Expected 16 checkpoints per arm')
    inventory, sequence = {}, {}
    trials = {arm:[inv[case, arm, 31] for case in CASES] for arm in ARMS}
    ids_seen, scores_seen = {}, {}
    for arm, rows in trials.items():
        for idx, r in enumerate(rows):
            check_measurements(r, idx)
            require(r['correct'] <= r['eos'] and r['free_tokens'] <= 12
                    and (r['eos'] or r['free_tokens'] == 12), f'Invalid answer for {arm} on {CASES[idx]}')
            key = (r['case'], r['output_text_sha256'], r['eos'])
            require(scores_seen.setdefault(key, r['correct']) == r['correct'], 'Inconsistent score')
        inventory[arm] = dict(**totals(rows), count=len(rows), correct=sum(r['correct'] for r in rows),
                              **paired(rows, trials['native']))
        previous = None
        checkpoints = [seq['sequence-1', arm, n] for n in steps]
        for r in checkpoints:
            check_measurements(r, 8, previous)
            check_quality(r, previous)
            previous = r
        final = checkpoints[-1]
        fields = ['free_tokens', 'eos', 'output_ids_sha256', 'output_text_sha256'] + QUALITY
        sequence[arm] = dict(**totals([final]), **{k:final[k] for k in fields},
                             valid_checkpoints=sum(r['valid_prefix'] for r in checkpoints),
                             same_native_output=int(final['output_ids_sha256'] ==
                                                    seq['sequence-1','native',4096]['output_ids_sha256']))
    for r in itertools.chain(inv.values(), seq.values()):
        signature = (r['output_text_sha256'], r['free_tokens'], r['eos'])
        require(ids_seen.setdefault(r['output_ids_sha256'], signature) == signature, 'Inconsistent output digest')
    for section in (inventory, sequence):
        ref = section['native']
        for values in section.values():
            for kind in ('decode','overall'):
                k = kind+'_appends_s'
                values[kind+'_rate_change_pct'] = 100*(values[k]/ref[k]-1)
            values['peak_saved_pct'] = 100*(1-values['peak_bytes']/ref['peak_bytes'])
    return dict(inventory=inventory, guided_vs_fixed=paired(trials['guided'], trials['fixed']),
                sequence=sequence)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path(__file__).resolve().parent/'data')
    args = parser.parse_args()
    try:
        print(json.dumps(audit(args.data), indent=2, allow_nan=False))
    except (ValueError, OSError, csv.Error) as exc:
        parser.error(str(exc))
