"""Study 11 paired latency estimates and 95% Fieller intervals."""
import math,statistics
ARMS=('native','guided','optimized','native_graph')
KEEP=(1,3,5,7,16,18,29,30)
COUNTS=((32736,2),(8192,1))
INDICES=(0,3,4,7,1,2,5,6)
def orders(width):
    for epoch in range(dict(COUNTS)[width]):
        for i in INDICES[::(-1 if epoch else 1)]:
            j=INDICES.index(i)
            row=tuple(ARMS[(j+a)%4] for a in (0,1,3,2))
            yield epoch,i,row[::-1] if epoch else row

def metric(x,y):
    # Invert the paired t statistic for the ratio of mean latency, x/y.
    # x is the baseline. Both arms complete identical work.
    n=len(x)
    assert n==len(y)==8 and all(math.isfinite(z) and z>0 for z in [*x,*y])
    a,b=statistics.fmean(x),statistics.fmean(y)
    u=2.3646242515927844**2/n
    A=b*b-u*statistics.variance(y)
    B=a*b-u*statistics.covariance(x,y)
    C=a*a-u*statistics.variance(x)
    disc=B*B-A*C
    ci=None
    if A>0 and disc>=-1e-12*max(1.,B*B):
        spread=math.sqrt(max(0.,disc))
        ci=[100*((B+z*spread)/A-1.) for z in (-1,1)]
    return dict(pct=100*(a/b-1),ci95_pct=ci,faster_prompts=sum(q>p for q,p in zip(x,y,strict=True)))

def analyze(width,rows,setup):
    rounds=dict(COUNTS)[width]
    assert len(rows)==len(ARMS)*8*rounds
    def vals(arm):return [r for r in rows if r['arm']==arm]
    def cluster(arm,key):
        trips=vals(arm)
        return [math.fsum(r[key] for r in trips if r['index']==i) for i in range(8)]
    def total(arm,key):return math.fsum(cluster(arm,key))
    def saved(arm,key):return 100*(1-total(arm,key)/total('native',key))
    groups={}
    for arm in ARMS:
        q=vals(arm)
        groups[arm]=dict(
            trials=len(q),correct=[sum(r['correct'] for r in q if r['round']==i) for i in range(rounds)],
            identical_native=sum(r['same_native'] for r in q),lost_native=sum(r['lost_native'] for r in q),
            gained_native=sum(r['gained_native'] for r in q),
            prefill_ms=1000*total(arm,'pre')/len(q),
            decode_ms=1000*total(arm,'decode')/len(q),combined_ms=1000*total(arm,'total')/len(q),
            decode_tps=31*len(q)/total(arm,'decode'),start_saved_pct=saved(arm,'start_bytes'),
            end_saved_pct=saved(arm,'end_bytes'),start_bytes=q[0]['start_bytes'],end_bytes=q[0]['end_bytes'],
            shared_process_peak_gib=max(x['peak'] for x in q)/2**30)
    checks=all(r['prefill_equal'] and r['output_parity'] and r['routing_parity'] and r['forced_repeat'] for r in rows)
    comp={}
    def overhead(a):
        if a=='optimized':return setup['setup_s']
        if a=='native_graph':return setup['graph_setup_s']
        return 0.
    for arm,base in [('guided','native'),('native_graph','native'),('optimized','guided'),
                     ('optimized','native'),('optimized','native_graph')]:
        k=arm+'_vs_'+base
        c={f:metric(cluster(base,f),cluster(arm,f)) for f in ('pre','decode','total','cuda','cold')}
        c['rounds']=[]
        for i in range(rounds):
            def time(a,f):return math.fsum(r[f] for r in vals(a) if r['round']==i)
            c['rounds'].append({f:100*(time(base,f)/time(arm,f)-1) for f in ('decode','total')})
        denom=total(arm,'total')+overhead(arm)
        c['with_setup_total_pct']=100*((total(base,'total')+overhead(base))/denom-1)
        saving=(total(base,'total')-total(arm,'total'))/len(vals(arm))
        c['break_even_requests']=math.ceil(max(0.,overhead(arm)-overhead(base))/saving) if saving>0 else None
        comp[k]=c
    opt=groups['optimized']
    verdict={}
    for base in ('native','native_graph'):
        c=comp['optimized_vs_'+base]
        quality=opt['correct']==groups[base]['correct'] and not opt['lost_native']
        memory=min(opt['start_saved_pct'],opt['end_saved_pct'])>=40
        point=all(c[f]['pct']>=0 for f in ('decode','total'))
        lower=all(c[f]['ci95_pct'] is not None and c[f]['ci95_pct'][0]>=0 for f in ('decode','total'))
        verdict[base]=dict(storage=memory,correctness=quality,control_checks=checks,
            both_rates_nonnegative=point,observed_pass=bool(memory and quality and checks and point),
            supported_pass=bool(memory and quality and checks and point and lower))
    return dict(width=width,rounds=rounds,arms=groups,comparisons=comp,optimized_against=verdict)
