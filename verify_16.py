"""Recompute Study 16 from numerical evidence. Python 3.10+, standard library only.

Stephane LEOPOLD, One Key per Pair (2026). See LICENSE.
Running this program never launches a model or contacts a server.
"""
import argparse
import itertools
import json
import math
import statistics as stats
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
POLICIES = ('mixed', 'int8', 'fp8')
GIB = 2**30

def require(ok, detail):
    if not ok:
        raise ValueError(detail)

def match(a, b, field):
    require(math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-8), (field, a, b))

def timing(a, b):
    def ratio(ids):
        return 100*(sum(b[j] for j in ids)/sum(a[j] for j in ids)-1)
    n=len(a)
    values=sorted(ratio(ids) for ids in itertools.product(range(n), repeat=n))
    return dict(a_vs_b_pct=ratio(range(n)),p025=values[int(.025*len(values))],
                p975=values[math.ceil(.975*len(values))-1])

def scheduling(group):
    rows=group['rows']
    steps=group['steps']
    need=sum(r['input_tokens']+r['output_tokens']-1 for r in rows)
    require(sum(s['tokens'] for s in steps)==need,'unexpected scheduled tokens')
    require(sum(s['preemptions'] for s in steps)==0,'preemption')
    require(sum(s['decode'] for s in steps)==sum(r['output_tokens']-1 for r in rows),'decode work')
    counts=[s['decode'] if s['tokens']==s['scheduled']==s['decode'] and not s['new'] else 0
            for s in steps]
    return max((n for n,seq in itertools.groupby(counts) if len(list(seq))>=2),default=0)

def main(write_plot):
    report=json.loads((ROOT/'studies/16-results.json').read_bytes())
    z=ZipFile(ROOT/'studies/16-evidence.zip')
    require(z.testzip() is None, 'ZIP integrity')
    def read(path):
        return json.loads(z.read(path))
    weights=read('weights.json')
    require(weights['revision']==report['revision'] and len(weights['weights'])==16 and
            sum(x['bytes'] for x in weights['weights'])==report['weight_bytes'],'model identity')
    require(read('reference/control.json')==read('control/control.json'),'five-layer transfer control')
    data=report['measures']
    masks={}
    durations={}
    plot=[]
    inputs=requests=checks=0
    for policy in POLICIES:
        test=data[policy]
        original=read(policy+'/groups.json')
        require(original['complete'] and original['workload_sha256']==report['invariants']['workload_sha256'],
                'workload or completeness')
        cache=test['cache']
        b16=2*4*128*2
        b8=2*4*(128+4)
        stride=b16*8+b8*40 if policy=='mixed' else b8*48
        page=stride*32//2
        blocks=(512*2**20)//page
        require(cache['reserved_per_rank']==512*2**20 and cache['blocks']==blocks
                and cache['tokens']==blocks*32 and cache['bytes_per_token']==stride
                and cache['allocated_per_rank']==page*blocks,'cache geometry')
        memory=read(policy+'/memory.json')
        guard=memory['protection']
        checks+=guard['samples']
        require(guard==test['protection'] and guard['peak_cgroup_swap']==guard['events']['oom_kill']==0
                and guard['min_available']>=12*GIB and guard['exit_code']==0,'RAM protection')
        require(min(r[1] for r in memory['samples'])>=guard['min_available'],'RAM time series')
        for i,rank in enumerate(cache['ranks']):
            require(rank['rank']==i and rank['num_blocks']==blocks and rank['kv_tensor_bytes']==page*blocks
                    and rank['model_dtype']=='bfloat16' and rank['layers']==48,'TP rank')
            require(max(v[1][str(i)][0] for v in memory['vram'])==cache['peak_used_mib'][str(i)],'VRAM peak')
            for layer in range(48):
                actual=rank['kv_per_layer'][str(layer)]
                expected=('auto' if policy=='mixed' and layer in (3,9,15,21,27,33,39,45)
                          else 'fp8_per_token_head' if policy=='fp8' else 'int8_per_token_head')
                require(actual[0]==expected and actual[2]=='TRITON_ATTN','dtype or attention backend')
            for layer in range(27):
                require(rank['offloaded_checksums'][str(layer)]==
                        weights['expert_partition_sha256'][i][str(layer)],'expert partition')
        groups=original['groups']
        rows=[r for g in groups for r in g['rows']]
        requests+=len(rows)
        inputs+=sum(r['input_tokens'] for r in rows)
        require(len(rows)==120 and sum(r['input_tokens'] for r in rows)==675840,'primary totals')
        require(sum(r['output_tokens'] for r in rows)==test['work']['output_tokens'],'output total')
        durations[policy]={}
        rates=[]
        for k in ('1','4','5'):
            n=int(k)
            perf=test['performance'][k]
            lots=[g for g in groups if g['name'].startswith('perf_'+k+'_')]
            require(len(lots)==6 and all(g['concurrency']==len(g['rows'])==n for g in lots),'group shape')
            perf_rows=[r for g in lots for r in g['rows']]
            require(all(r['input_tokens']==4096 and r['output_tokens']==16 for r in perf_rows),'work')
            secs=[g['seconds'] for g in lots]
            durations[policy][k]=secs
            rate=16*len(perf_rows)/sum(secs)
            rates.append(rate)
            match(rate,perf['output_tokens_s'],'throughput')
            for s,t in zip(secs,perf['trials_tps'],strict=True):
                match(n*16/s,t,'per-repetition throughput')
            for src,dst in [('ttft_s','first_visible'),('latency_s','e2e')]:
                times=sorted(r[src] for r in perf_rows)
                match(stats.median(times),perf[dst+'_median_s'],'median')
                match(times[math.ceil(len(times)*.95)-1],perf[dst+'_p95_s'],'p95')
            sustained=[scheduling(g) for g in lots]
            require(sustained==perf['sustained_peak']==[min(n,blocks//129)]*6,'scheduler capacity')
        ordered=[sorted(r['ttft_s'] for r in g['rows']) for g in lots]
        ranks=[stats.median(x) for x in zip(*ordered)]
        qrows=[r for g in groups if g['name'].startswith('quality_') for r in g['rows']]
        q=test['quality']
        masks[policy]=[r['correct'] for r in qrows]
        require(len(qrows)==60 and masks[policy]==q['by_case'] and sum(masks[policy])==q['correct'],'scores')
        for field,kind in [('hops','by_hops'),('input_tokens','by_length')]:
            for key,counts in q[kind].items():
                hits=[r['correct'] for r in qrows if r[field]==int(key)]
                require(len(hits)==counts['n'] and sum(hits)==counts['correct'],'strata')
        position=[]
        for pos in (.07,.49,.93):
            matched=[r['correct'] for r in qrows if r['hops']==2 and r['code_position']==pos]
            require(len(matched)==10,'position balance')
            position.append(sum(matched))
        plot.append(dict(policy=policy,blocks=blocks,positions=32*blocks,rank_seconds=ranks,
                         rates=rates,trials=[80/t for t in secs],two_link_hits=position))
        print(policy,'blocks',blocks,'rates',*[f'{r:.4f}' for r in rates],
              'correct',q['correct'],'of 60','two-link hits by position',position)
    require((requests,inputs,checks)==(360,2027520,97499),'counts')
    for a,b in itertools.combinations(POLICIES,2):
        pair=report['pairs'][a+'_vs_'+b]
        discord=[(x,y) for x,y in zip(masks[a],masks[b],strict=True) if x!=y]
        n=len(discord)
        win=sum(x for x,_ in discord)
        p=min(1,2*sum(math.comb(n,i) for i in range(min(win,n-win)+1))/2**n)
        require([win,n-win]==[pair['quality']['only_a'],pair['quality']['only_b']],'pairing')
        match(p,pair['quality']['mcnemar_exact_two_sided'],'McNemar')
        for k in ('1','4','5'):
            for name,value in timing(durations[a][k],durations[b][k]).items():
                match(value,pair['throughput'][k][name],'bootstrap')
    aux=read('aux-fp8/groups.json')
    partial=report['auxiliary_incomplete']
    require(not aux['complete'] and partial['excluded_from_primary'],'auxiliary segregation')
    qrows=[r for g in aux['groups'] if g['name'].startswith('quality_') for r in g['rows']]
    require(len(qrows)==48 and all(r['output_tokens']==6 for r in qrows)
            and [r['correct'] for r in qrows]==masks['fp8'][:48] and sum(masks['fp8'][:48])==30,'partial scores')
    for k in ('1','4','5'):
        batches=[g for g in aux['groups'] if g['name'].startswith('perf_'+k+'_')]
        require(len(batches)==3,'partial batch count')
        p=partial['performance'][k]
        match(48*int(k)/sum(b['seconds'] for b in batches),p['output_tokens_s'],'auxiliary rate')
        steps=[s for g in batches for s in g['steps']
               if s['tokens']==s['scheduled']==s['decode']==int(k) and not s['new']]
        require(len(steps)==p['pure_decode_steps'] and all(s['attention_layers']==48 for s in steps),'instrumentation')
        match(stats.median(s['attn_ms_rank0'] for s in steps),p['attention_ms_rank0_median'],'attention time')
        match(1000*stats.median(s['duration_s'] for s in steps),p['step_ms_median'],'step time')
    dest=ROOT/'papers/16-plot.json'
    if write_plot:
        dest.write_text(json.dumps(plot,indent=2)+'\n',encoding='utf-8')
    require(json.loads(dest.read_bytes())==plot,'figure inputs')
    print('Verified 360 primary requests, 2,027,520 input tokens and 78 separate auxiliary records.')

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--write-plot',action='store_true',help='regenerate figure input from checked evidence')
    main(ap.parse_args().write_plot)
