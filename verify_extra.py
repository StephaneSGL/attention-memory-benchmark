"""Audit the cache experiments from the public tables. Run with Python 3.10+."""
import csv
import json
import math
import sys
from itertools import permutations
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / 'methods'))
from calibration import protected
from longcases import cases

GROUPS = ('short', '8192', '32736')
MODELS = {5: ('q32', 'm24', 'l70', 'q30'), 6: ('q30',)}
ARMS = {5: ('native', 'packed'), 6: ('native', 'fixed', 'guided')}


def read(name):
    with (ROOT / 'data' / (name + '.csv')).open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def annex(name):
    return json.loads((ROOT / 'annexes' / (name + '.json')).read_text(encoding='utf-8'))


def unique(rows, key):
    index = {key(row): row for row in rows}
    assert len(index) == len(rows)
    return index


def check_routing(routes, count):
    assert routes['observations'] == count
    for name in ('set_flips', 'slots_lost', 'top1', 'tv'):
        values = routes[name]
        assert len(values) == 48
        assert all(0 <= x <= count * (8 if name == 'slots_lost' else 1.01) for x in values)
    for lost, changed in zip(routes['slots_lost'], routes['set_flips']):
        assert changed <= lost <= 8 * changed


def metrics(batch, lengths, env, order, logits):
    arm = batch['arm']
    b = len(lengths)
    width = max(lengths)
    steps = 11 if b == 8 else 31
    depth, heads = env['depth'], env['kv_heads']
    assert env['head_dim'] == 128 and env['kv_dtype'] == 'BF16'
    packed = arm == 'packed'
    retained = max(n - 16 * ((n - 5) // 32) for n in lengths) if packed else width
    q = 40 if arm in ('fixed', 'guided') else 0
    units = b * heads * 2 * 128
    bf16 = 2 * units * retained * (depth - q)
    int8 = units * retained * q
    scales = int8 // 64
    meta = b * 4 if q else 0
    if packed:
        meta = (retained + 32) * b * heads * depth * (4 if b == 8 else 2)
    start = bf16 + int8 + scales + meta
    end = start + 2 * units * steps * depth
    expected = dict(rank=order.index(arm), prompts=b, width=width, steps=steps,
                    layers=depth, retained=retained, released=2 * (depth if packed else q),
                    bf16_bytes=bf16, int8_bytes=int8, scale_bytes=scales, metadata_bytes=meta,
                    start_bytes=start, end_bytes=end, logits_equal=logits)
    for name, value in expected.items():
        assert batch[name] == str(value), (name, batch[name], value)
    wall = [float(batch[f'decode_{i}_s']) for i in range(1, 4)]
    gpu = [float(batch[f'cuda_{i}_ms']) for i in range(1, 4)]
    pre = float(batch['prefill_s'])
    assert all(0 < t < 1200 for t in wall + [pre]) and all(0 < t < 1200000 for t in gpu)
    live, peak = int(batch['live_bytes']), int(batch['peak_bytes'])
    assert 0 < live < peak
    return dict(pre=pre, decode=median(wall), first=wall[0], gpu=median(gpu) / 1000,
                total=pre + median(wall), start=start, end=end, kv=bf16 + int8,
                peak=peak, live=live, appends=steps * b)


def summarize(key, scores, seq, ref, routers):
    campaign, model, group, arm = key
    def total(k, rows=seq):
        return sum(x[k] for x in rows)
    def change(k):
        return 100 * (total(k, ref) / total(k) - 1)
    def saved(k):
        return 100 * (1 - total(k) / total(k, ref))
    def wins(k):
        return sum(a[k] < b[k] for a, b in zip(seq, ref, strict=True))
    def count(k):
        return sum(int(x[k]) for x in scores)
    available = campaign == 6 or group == 'short'
    n = len(scores)
    gains = sum(x['delta'] == '1' for x in scores)
    losses = sum(x['delta'] == '-1' for x in scores)
    result = dict(campaign=campaign, model=model, context=group, arm=arm,
                  questions=n, correct=count('correct'), identical=count('same_tokens'),
                  same_first=count('same_first'), gains=gains, losses=losses,
                  losses_first_changed=sum(x['delta']=='-1' and x['same_first']=='0' for x in scores),
                  truncated=n-count('stopped'), previous_native=count('previous_native') if available else '',
                  same_logits=sum(x['logits_equal'] for x in routers) if routers else '',
                  kv_saved_pct=saved('kv'), start_pct=saved('start'), end_pct=saved('end'),
                  cache_mib=total('start') / 8 / 2**20,
                  live_saved_mib=(total('live', ref)-total('live')) / 8 / 2**20,
                  peak_gib=max(x['peak'] for x in seq) / 2**30, pre_ms=125 * total('pre'),
                  decode_tps=total('appends') / total('decode'),
                  decode_pct=change('decode'), first_pct=change('first'), gpu_pct=change('gpu'),
                  total_pct=change('total'), total_ms=125 * total('total'),
                  decode_wins=wins('decode'), faster=wins('total'))
    if routers:
        def tally(k):
            if arm == 'native':
                return 0
            return sum(sum(x[arm][k][i] for x in routers) for i in range(48))
        count_routes = 48 * 6 * n
        result.update(router_observations=count_routes, flips=tally('set_flips'),
                      set_changed_pct=100*tally('set_flips')/count_routes,
                      slots_kept_pct=100-100*tally('slots_lost')/(8*count_routes),
                      top1_changed_pct=100*tally('top1')/count_routes,
                      mean_weight_tv=tally('tv')/count_routes)
    else:
        result.update(router_observations='', flips='', set_changed_pct='', slots_kept_pct='',
                      top1_changed_pct='', mean_weight_tv='')
    result['joint_pass'] = int(gains == losses and min(saved('start'), saved('end')) >= 40
                               and min(change('decode'), change('total')) >= 0)
    return result


def recompute():
    def key(r):
        return int(r['campaign']), r['model'], r['context'], r['arm']
    batches = unique(read('cache_batches'), lambda r: (*key(r), int(r['batch'])))
    trials = unique(read('cache_trials'), lambda r: (*key(r), r['question']))
    assert len(batches) == 264 and len(trials) == 880
    short = [(r['question'], int(r['expected'])) for r in read('questions') if r['split']=='validation']
    long = [(r['id'], r['answer']) for r in cases()]
    assert len(short) == 64 and len(long) == 8
    envs = annex('4-environment')
    routing = annex('5-6-routing')
    cal = routing['calibration']
    check_routing(cal['routes'], 192)
    assert cal['keep'] == protected(cal['routes']) == [1, 3, 5, 7, 16, 18, 29, 30]
    assert cal['fixed'] == list(range(3, 48, 6))
    routes = unique(routing['batches'], lambda r: (r['group'], r['index']))
    assert len(routes) == 24
    for campaign, models in MODELS.items():
        orders = list(permutations(ARMS[campaign]))
        for model in models:
            env = envs[model]
            for g, group in enumerate(GROUPS):
                questions = short if group == 'short' else long
                b = len(questions) // 8
                lengths = env['input_lengths'] if group == 'short' else [int(group)] * 8
                routers = [routes[group, i] for i in range(8)] if campaign == 6 else []
                for r in routers:
                    for arm in ('fixed', 'guided'):
                        check_routing(r[arm], b * 6)
                for arm in ARMS[campaign]:
                    setting = campaign, model, group, arm
                    seq, scores = [], []
                    for i in range(8):
                        order = orders[(i + 2 * g) % len(orders)]
                        logits = int(routers[i]['logits_equal']) if routers else ''
                        seq.append(metrics(batches[(*setting, i)], lengths[b*i:b*(i+1)], env, order, logits))
                    if arm == 'native':
                        ref = seq
                    for j, (question, target) in enumerate(questions):
                        row = trials[(*setting, question)]
                        base = trials[campaign, model, group, 'native', question]
                        assert int(row['batch']) == j // b and int(row['input_tokens']) == lengths[j]
                        assert int(row['expected']) == target
                        for flag in ('correct','stopped','same_tokens','same_first'):
                            assert row[flag] in ('0','1')
                        assert 1 <= int(row['output_tokens']) <= 12
                        assert row['stopped'] == '1' or int(row['output_tokens']) == 12
                        assert row['correct'] <= row['stopped']
                        assert row['previous_native'] == ('1' if campaign == 6 or b == 8 else '')
                        assert int(row['delta']) == int(row['correct']) - int(base['correct'])
                        assert row['same_tokens'] <= row['same_first']
                        if row['same_tokens'] == '1':
                            assert all(row[k] == base[k] for k in ('stopped','correct','output_tokens'))
                        if arm == 'native':
                            assert row['same_tokens'] == '1'
                        scores.append(row)
                    yield summarize(setting, scores, seq, ref, routers)


def compare(row, expected):
    for k, v in expected.items():
        if isinstance(v, float):
            assert math.isclose(float(row[k]), v, rel_tol=1e-12, abs_tol=1e-12), (k, row[k], v)
        else:
            assert str(row[k]) == str(v), (k, row[k], v)


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Run without -O to enable audit checks.')
    saved = read('cache_studies')
    assert len(saved) == 33
    for row, expected in zip(saved, recompute(), strict=True):
        assert row.keys() == expected.keys()
        compare(row, expected)
    assert not any(int(r['joint_pass']) for r in saved)
    print('Campaigns 5 and 6 verified. 33 settings, 880 scores, 264 batch records, 792 timed continuations.')
