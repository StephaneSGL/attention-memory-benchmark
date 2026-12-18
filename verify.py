"""Offline verification without model weights. Python 3.11+."""
from pathlib import Path
import csv
import tempfile
import zipfile
import hashlib
import json
import math
import subprocess
import sys
from collections import Counter, defaultdict

ROOT = Path(__file__).resolve().parent
def table(name):
    with (ROOT / 'data' / (name+'.csv')).open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))

def key(row):
    return row['campaign'], row['model'], row['arm']

def comparisons(outcomes, arm, base):
    # Treat the four models as a single group per question.
    differences = Counter()
    wins = losses = 0
    for (stage, model, method, q), y in outcomes.items():
        if stage == '3' and method == arm:
            delta = y - outcomes[stage, model, base, q]
            differences[q] += delta
            wins += int(delta > 0)
            losses += int(delta < 0)
    assert len(differences) == 64
    dist = Counter({0:1})
    for d in differences.values():
        nxt = Counter()
        for v, n in dist.items():
            nxt[v+d] += n
            nxt[v-d] += n
        dist = nxt
    extreme = sum(n for v,n in dist.items() if abs(v) >= abs(wins-losses))
    print(arm, base, wins, losses, dict(sorted(Counter(differences.values()).items())), extreme / 2**64)

def verify():
    questions = {(x['split'], x['question']) for x in table('questions')}
    assert len(questions) == 80
    trials = table('trials')
    outcomes = {(*key(r), r['question']):int(r['correct']) for r in trials}
    assert len(trials) == len(outcomes) == 7280
    groups = defaultdict(list)
    for r in trials:
        c, m, a = key(r)
        q = r['question']
        assert ('validation' if c=='3' else 'pilot', q) in questions
        y = outcomes[c,m,a,q]
        assert y in (0,1) and y - outcomes[c,m,'native',q] == int(r['delta'])
        assert not y or (int(r['stopped']) and not int(r['nonfinite']))
        assert 1 <= int(r['output_tokens']) <= 12
        groups[key(r)].append(r)
    times = Counter()
    for r in table('timings'):
        times[key(r)] += float(r['seconds'])
    scores = table('scores')
    assert set(map(key,scores)) == set(groups) == set(times)
    assert len(scores) == len(groups) == 311
    for r in scores:
        g = groups[key(r)]
        assert len(g) == int(r['n']) == (64 if r['campaign']=='3' else 16)
        assert math.isclose(times[key(r)],float(r['seconds']))
        assert sum(int(x['correct']) for x in g) == int(r['correct'])
        assert sum(int(x['same_tokens']) for x in g) == int(r['same'])
        assert sum(int(x['stopped'])==0 for x in g) == int(r['cuts'])
        for col, sign in [('won','1'),('lost','-1')]:
            assert sum(x['delta']==sign for x in g) == int(r[col])
        for cat in ['arithmetic','code','logic','lookup']:
            assert sum(int(x['correct']) for x in g if x['question'].startswith(cat+'-')) == int(r[cat])
    totals = Counter()
    for r in scores:
        if r['campaign']=='3':
            totals[r['arm']] += int(r['correct'])
    assert totals == dict(native=138,dense=137,alternate=139,R058=134,R059=136,den59=130,
                          R040=122,mix10=134,dense5=139,alt5=132,R058x5=135,R059x5=135)
    print('7280 observations, 311 configurations, 80 questions')
    print('Method, reference, wins, losses, question-level difference counts, two-sided p')
    for test, ref in [('R059','native'),('R059','alternate'),('R059','R058'),
                      ('R059x5','native'),('R059x5','alt5'),('R059x5','R058x5')]:
        comparisons(outcomes, test, ref)
    fixture = ROOT / 'annexes/reference-fixtures.zip'
    assert hashlib.sha256(fixture.read_bytes()).hexdigest() == "1f980bcab5c2f8da81192ce0f78b21623e4597336e7fa1e1f3b00c8aa118f14c"
    with tempfile.TemporaryDirectory() as folder:
        with zipfile.ZipFile(fixture) as archive:
            archive.extractall(folder)
        replay(Path(folder))

def replay(folder):
    count=0
    for file in sorted((ROOT/'annexes').glob('3-*-measurements.json')):
        for row in json.loads(file.read_text()):
            if row['event']!='replay':
                continue
            (path,) = folder.glob('r*/'+row['file']+'.json')
            assert row['ok'] and hashlib.sha256(path.read_bytes()).hexdigest() == row['sha']
            if '--math' in sys.argv:
                out = subprocess.check_output([sys.executable,'-B',path.with_suffix('.py')],cwd=path.parent)
                assert out==path.read_bytes(), path
            count += 1
    assert count==10
    print('10 mathematical checks', 'recomputed' if '--math' in sys.argv else 'verified by digest')
if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run without -O')
    verify()
