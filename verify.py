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

def verify_cache(groups):
    from statistics import mean, median
    env = json.loads((ROOT/'annexes/4-environment.json').read_text())
    assert set(env)=={'q32','m24','l70','q30'}
    measurements = table('cache_replays')
    runs = {}
    for r in measurements:
        m,arm = r['model'],r['arm']
        v = {k:float(n) for k,n in r.items() if k not in ('model','arm')}
        rep,start = int(v['repeat']),int(v['start'])
        assert rep in range(6) and start in range(0,64,8)
        d = env[m]
        depth = 0 if arm=='native' else int(arm[-1])
        lengths = d['input_lengths'][start:start+8]
        width = max(lengths)
        stored = max(n-16*((n-5)//32) for n in lengths) if arm.startswith('packed') else width
        assert [v['width'],v['stored_width'],v['layers'],v['batch']]==[width,stored,depth,8]
        assert v['released_tensors']==2*depth*int(arm.startswith('packed'))
        assert 8<=v['decode_slots']<=88 and v['decode_slots']%8==0
        for phase,offset in [('post',0),('last',v['decode_slots']/8)]:
            unit = 8*d['kv_heads']*d['head_dim']*4
            selected = depth*unit*(stored+offset)
            assert v[phase+'_selected']==selected
            assert v[phase+'_kv']==selected+(d['depth']-depth)*unit*(width+offset)
            assert v[phase+'_meta']==depth*8*d['kv_heads']*(stored+11)*4
        for phase in ('start','before','after','finish'):
            assert 0<v[phase+'_allocated']<=v[phase+'_peak']
        assert min(v[k] for k in ('decode_ms','prefill_ms','cuda_ms'))>0
        v['live']=(v['after_allocated']-v['start_allocated'])/2**20
        v['final']=(v['finish_allocated']-v['start_allocated'])/2**20
        v['peak']=max(v[p+'_peak'] for p in ('before','after','finish'))/2**20
        v['adjusted_peak']=v['peak']-v['start_allocated']/2**20
        v['total_ms']=v['decode_ms']+v['packing_ms']+v['prefill_ms']
        runs[m,arm,rep,start]=v
    assert len(measurements)==len(runs)==960
    paired=table('cache_pairs')
    pairs={(r['model'],int(r['layers']),r['question']):r for r in paired}
    assert len(pairs)==len(paired)==512
    summaries=table('cache_comparison')
    assert {(r['model'],int(r['layers'])) for r in summaries}=={(m,n) for m in env for n in (1,5)}
    assert len(summaries)==8
    for m in env:
        for i in range(0,64,8):
            for rep in range(6):
                records=[runs[m,a,rep,i] for a in ('native','full1','packed1','full5','packed5')]
                assert sorted(r['order'] for r in records)==list(range(5))
                assert len({r['decode_slots'] for r in records})==1
    for row in summaries:
        m,depth=row['model'],int(row['layers'])
        def check(field,value):
            assert math.isclose(float(row[field]),value,abs_tol=1e-8,rel_tol=1e-9),(m,depth,field,value)
        def select(arm):
            return [runs[m,arm,r,i] for r in range(6) for i in range(0,64,8)]
        full,packed='full'+str(depth),'packed'+str(depth)
        f,p,n=map(select,[full,packed,'native'])
        for arm,field in [(full,'correct_full'),(packed,'correct_packed'),('native','correct_native')]:
            g=groups['4',m,arm]
            assert [int(r['input_tokens']) for r in g]==env[m]['input_lengths']
            check(field,sum(int(r['correct']) for r in g))
        gr=groups['4',m,packed]
        ps=[pairs[m,depth,r['question']] for r in gr]
        for x,y,z in zip(gr,groups['4',m,full],ps):
            assert x['question']==y['question']
            assert int(z['gain'])==int(x['correct'])-int(y['correct'])
            assert int(z['same_first_token'])==1
            if int(z['identical']):assert z['gain']=='0'
        check('cuts',sum(r['stopped']=='0' for r in gr))
        check('lookup',sum(int(r['correct']) for r in gr if r['question'].startswith('lookup-')))
        check('same_native',sum(int(r['same_tokens']) for r in gr))
        check('same_prior',sum(int(r['same_prior']) for r in ps))
        check('identical_sequences',sum(int(r['identical']) for r in ps))
        check('packed_lost_vs_full',sum(r['gain']=='-1' for r in ps))
        check('packed_won_vs_full',sum(r['gain']=='1' for r in ps))
        def diff(k,base=f):return [a[k]-b[k] for a,b in zip(base,p)]
        saved=sum(diff('post_kv'))
        check('saved_payload_mib',saved/48/2**20)
        check('metadata_mib',mean(r['post_meta'] for r in p)/2**20)
        check('fraction_pct',100*saved/sum(x['post_selected'] for x in f))
        check('whole_cache_pct',100*saved/sum(x['post_kv'] for x in f))
        check('live_vs_full_mib',mean(diff('live')))
        check('live_vs_native_mib',mean(diff('live',n)))
        check('live_min_mib',min(diff('live',n)))
        check('live_max_mib',max(diff('live',n)))
        check('final_live_vs_native_mib',mean(diff('final',n)))
        def peak(x,k='peak'):return max(r[k] for r in x)
        check('peak_vs_full_mib',peak(f,'adjusted_peak')-peak(p,'adjusted_peak'))
        check('peak_increase_mib',peak(p)-peak(n))
        check('peak_packed_gib',peak(p)/1024)
        check('native_peak_gib',peak(n)/1024)
        check('extra_packing_ms',-mean(diff('packing_ms')))
        check('decode_saved_ms',mean(diff('decode_ms')))
        def by_round(g,k):return [sum(x[k] for x in g[j:j+8]) for j in range(0,48,8)]
        def delta(g,k):return [100*(t/u-1) for t,u in zip(by_round(g,k),by_round(p,k))]
        for label,g in [('native',n),('full',f),('packed',p)]:
            rates=[1000*k/ms for k,ms in zip(by_round(g,'decode_slots'),by_round(g,'decode_ms'))]
            check('median_'+label+'_slots_s',median(rates))
        rates=delta(f,'decode_ms')
        check('median_pct_vs_full',median(rates))
        check('min_pct',min(rates))
        check('max_pct',max(rates))
        check('faster_rounds',sum(x>0 for x in rates))
        check('cuda_pct',median(delta(f,'cuda_ms')))
        check('median_pct_vs_native',median(delta(n,'decode_ms')))
        check('combined_pct_vs_native',median(delta(n,'total_ms')))
        check('combined_pct_vs_full',median(delta(f,'total_ms')))
    print('960 replay batches, 512 matched sequences and 8 physical cache comparisons verified')

def verify():
    questions = {(x['split'], x['question']) for x in table('questions')}
    assert len(questions) == 80
    trials = table('trials')
    outcomes = {(*key(r), r['question']):int(r['correct']) for r in trials}
    assert len(trials) == len(outcomes) == 8560
    groups = defaultdict(list)
    for r in trials:
        c, m, a = key(r)
        q = r['question']
        assert ('validation' if c in ('3','4') else 'pilot', q) in questions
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
    assert len(scores) == len(groups) == 331
    for r in scores:
        g = groups[key(r)]
        assert len(g) == int(r['n']) == (64 if r['campaign'] in ('3','4') else 16)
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
    assert len(table('timings'))==1168
    assert Counter(r['campaign'] for r in trials)=={'1':112,'2':4096,'3':3072,'4':1280}
    assert Counter(r['campaign'] for r in scores)=={'1':7,'2':256,'3':48,'4':20}
    assert {a:sum(int(r['correct']) for r in scores if r['campaign']=='4' and r['arm']==a)
            for a in ['native','full1','packed1','full5','packed5']}==dict(native=138,full1=136,packed1=136,full5=137,packed5=138)
    print('8560 observations, 331 configurations, 80 questions')
    verify_cache(groups)
    print('Campaign 3: comparison of the original selection rules')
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
