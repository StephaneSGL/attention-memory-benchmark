"""Recompute paired choice and timing results from public numeric records."""
import csv
import json
import math
import shutil
import statistics
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

if not __debug__:
    raise RuntimeError("Run with Python assertions enabled")
ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'studies/09-11'
sys.path.insert(0,str(DATA))
import metrics, paired, sensitivity, timing


def load(name):
    return json.loads((DATA/name).read_bytes())


def check(observed, expected, key='result'):
    if isinstance(expected,dict):
        assert observed.keys()==expected.keys(), (key,observed.keys()^expected.keys())
        for k in expected:
            check(observed[k], expected[k], key+'.'+k)
    elif isinstance(expected,list):
        for i,(a,b) in enumerate(zip(observed,expected,strict=True)):
            check(a,b,key+str(i))
    elif type(expected) is float:
        assert math.isclose(observed,expected,abs_tol=1e-10,rel_tol=1e-10),(key,observed,expected)
    else:
        assert observed==expected,(key,observed,expected)


def choices(no,arms):
    suites=defaultdict(list)
    with (DATA/f'choices-{no}.csv').open(newline='') as f:
        for x in csv.DictReader(f):
            rows=suites[x['suite']]
            assert int(x['row'])==len(rows)
            m=dict(index=len(rows),stem=int(x['stem_group']))
            if no==10:
                m['source']=int(x['source_group'])
            choices={}
            for arm in arms:
                r={s:int(x[arm+'_'+s]) for s in ('correct','flips','tie','response_group')}
                r['nll']=float(x[arm+'_nll'])
                assert 0<=r['nll'] and math.isfinite(r['nll'])
                assert 0<=r['flips']<=96 and r['tie'] in (0,1) and r['correct'] in (0,1)
                g=r['response_group']
                assert 0<=g<=len(choices) and choices.setdefault(g,r['correct'])==r['correct']
                if no==10:
                    r['fractional']=float(x[arm+'_fractional'])
                    assert 0<=r['fractional']<=1
                else:
                    r['stem']=m['stem']
                m[arm]=r
            assert m['native']['flips']==0 and sum(choices.values())<=1
            rows.append(m)
    return suites


def study9():
    d=choices(9,paired.ARMS)
    assert {s:len(r) for s,r in d.items()}=={'pro':12032,'mmlu':14042}
    pro={x['stem'] for x in d['pro']}
    assert len(pro&{x['stem'] for x in d['mmlu']})==6512
    d['mmlu_excluding_shared_stems']=[x for x in d['mmlu'] if x['stem'] not in pro]
    summary=load('summary-9.json')
    sensitivity_rows={}
    for suite,rows in d.items():
        first={}
        for x in rows:
            first.setdefault(x['stem'],x)
        actual=paired._summarize(rows)
        actual['first_per_stem']=paired._summarize(list(first.values()))
        if suite in ('pro','mmlu'):
            actual['tied_top_logits']={a:sum(x[a]['tie'] for x in rows) for a in paired.ARMS}
        check(actual,{k:summary[suite][k] for k in actual},suite)
        sensitivity_rows[suite]=[dict(stem=x['stem'],**{a:x[a]['correct'] for a in paired.ARMS}) for x in rows]
    check(sensitivity.analyze(sensitivity_rows,summary),load('sensitivity-9.json'))
    print('Study 9: 26,074 paired questions, primary contrast and post-hoc margins verified.')


def study10():
    d=choices(10,metrics.ARMS)
    s=metrics.analyze(d)
    source=load('summary-10.json')
    check(s,{k:source[k] for k in s})
    for audit in source['calibration'].values():
        selected=metrics._selection(audit['js'],audit['changed'])
        check(selected,audit['keep'])
        check(selected,source['calibration']['hella']['keep'])
    all_rows=sum((d[k] for k in ('hella','swag','race')),[])
    first={}
    for x in all_rows:
        first.setdefault(x['stem'],x)
    ref=load('routing-10.json')
    for k,rows in {**d,'all':all_rows,'first_per_stem':list(first.values())}.items():
        comp=s[k]['contrasts']['joint_vs_output']
        u,v=(sum(x[a]['flips'] for x in rows) for a in ('output','joint'))
        assert ref[k]['output_mismatches']==u and ref[k]['joint_mismatches']==v
        check(100*(u-v)/u,ref[k]['reduction_pct'])
        for a,b in [('routing_pp','changes_pp'),('accuracy_pp','accuracy_pp')]:
            check(dict(mean=comp[a]['delta'],ci95=comp[a]['ci95']),ref[k][b])
        for q in ('gains','losses'):
            check(comp[q],ref[k]['answer_'+q])
    print('Study 10: 34,982 paired questions, calibration ranks, clustered intervals and routing verified.')


def study11():
    ref=load('summary-11.json')
    grouped=defaultdict(list)
    with (DATA/'timings-11.csv').open(newline='') as f:
        for row in csv.DictReader(f):
            r={k:v if k=='arm' else json.loads(v.lower()) for k,v in row.items()}
            assert r['decode']==statistics.median(r['wall_s'])
            assert r['cuda']==statistics.median(r['cuda_ms'])/1000
            assert r['total']==r['pre']+r['decode'] and len(r['wall_s'])==3
            grouped[r['width']].append(r)
    assert set(grouped)=={8192,32736}
    for width,rows in grouped.items():
        expected=[(i,j,rank,a) for i,j,group in timing.orders(width) for rank,a in enumerate(group)]
        assert [(r['round'],r['index'],r['rank'],r['arm']) for r in rows]==expected
        check(timing.analyze(width,rows,ref['setup']),ref['groups'][str(width)])
    print('Study 11: all 96 rows, paired timing ratios and graph-matched controls verified.')


def earlier():
    with (DATA/'timings-6.csv').open(newline='') as f:
        rows={(x['width'],x['arm'],int(x['index'])):x for x in csv.DictReader(f)}
    assert len(rows)==48
    for w in ('8192','32736'):
        ref=load('baseline-6.json')[w]
        for k,keys in [('prefill',['pre_ms']),('decode',['decode_ms']),('total',['pre_ms','decode_ms'])]:
            times=[[sum(float(rows[w,a,i][v]) for v in keys) for i in range(8)] for a in ['native','guided']]
            x,y=map(statistics.mean,times)
            check(dict(native_ms=x,guided_ms=y,gap_ms=y-x,throughput=timing.metric(*times)),ref[k])
    with tempfile.TemporaryDirectory() as d:
        for name in ('analyze','routing'):
            p=Path(d)/(name+'.py')
            shutil.copyfile(DATA/p.name,p)
            subprocess.run([sys.executable,'-B',str(p),str(ROOT/'data')],check=True,stdout=subprocess.DEVNULL)
        for t in ['routing.json','reanalysis.json']:
            check(json.loads((Path(d)/t).read_bytes()),load(t))
    print('Earlier analyses: Study 6 paired latencies and Study 7 format and routing checks verified.')


if __name__=='__main__':
    study9()
    study10()
    study11()
    earlier()
