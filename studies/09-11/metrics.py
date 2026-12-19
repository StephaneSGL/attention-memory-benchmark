"""Paired source-clustered inference for the frozen direct-choice design."""
import math
from collections import defaultdict
from statistics import NormalDist

Z=NormalDist()
ARMS=('native','fixed','guided','output','joint')
CONTRASTS=(('guided','native'),('guided','fixed'),('joint','output'),
           ('joint','fixed'),('joint','native'),('output','native'),
           ('fixed','native'),('joint','guided'))

def clusters(records):
    """Connect all sources that supply any common normalized text."""
    parent={r['source']:r['source'] for r in records}
    def find(v):
        while parent[v]!=v:
            parent[v]=parent[parent[v]]
            v=parent[v]
        return v
    stems={}
    for r in records:
        x=r['source']
        y=stems.setdefault(r['stem'],x)
        parent[find(x)]=find(y)
    return [find(r['source']) for r in records]

def effect(differences,groups,scale=100.):
    n=len(groups)
    assert n==len(differences)>0
    mean=math.fsum(differences)/n
    sums=defaultdict(list)
    for x,g in zip(differences,groups,strict=True):sums[g].append(x-mean)
    k=len(sums)
    delta=scale*mean
    ss=math.fsum(math.fsum(v)**2 for v in sums.values())
    if k<=1 or not ss:
        return dict(delta=delta,se=None,ci90=None,ci95=None)
    se=scale*math.sqrt((k/(k-1))*ss)/n
    def ci(p):
        half=se*Z.inv_cdf(p)
        return [delta-half,delta+half]
    return dict(delta=delta,se=se,ci90=ci(.95),ci95=ci(.975))

def contrast(records,labels,a,b):
    def diff(key):return [r[a][key]-r[b][key] for r in records]
    d=diff('correct')
    c=effect(d,labels)
    se=c['se']; delta=c['delta']
    tost={}
    for m in (.10,.25,.50):
        p=Z.cdf((abs(delta)-m)/se) if se else None
        tost[f'{m:.2f}']=dict(p=p,inside=bool(se and abs(delta)+Z.inv_cdf(.95)*se<m))
    return dict(accuracy_pp=c,gains=d.count(1),losses=d.count(-1),equivalence=tost,
                p_greater=Z.cdf(-delta/se) if se else None,
                positive_lower95=bool(se and c['ci95'][0]>0),
                nll_nats=effect(diff('nll'),labels,1),
                routing_pp=effect(diff('flips'),labels,100/96),
                split_ties_pp=effect(diff('fractional'),labels))

def summary(records):
    n=len(records)
    labels=clusters(records)
    per_arm={}
    for a in ARMS:
        def total(key):return math.fsum(r[a][key] for r in records)
        correct=int(total('correct'))
        per_arm[a]=dict(correct=correct,accuracy=100*correct/n,
            mean_nll=total('nll')/n,changed_sets_pct=100*total('flips')/(96*n),
            top_ties=int(total('tie')),fractional_accuracy=100*total('fractional')/n,
            different_from_native=sum(r[a]['response_group']!=r['native']['response_group'] for r in records))
    return dict(n=n,clusters=len(set(labels)),arms=per_arm,
                contrasts={a+'_vs_'+b:contrast(records,labels,a,b) for a,b in CONTRASTS})

def analyze(by_suite):
    counts={'hella':10042,'swag':20006,'race':4934}
    assert set(counts)==set(by_suite)
    records=[]; result={}; first={}
    for key,n in counts.items():
        rec=by_suite[key]
        assert [x['index'] for x in rec]==list(range(n))
        result[key]=summary(rec)
        records.extend(rec)
        for x in rec:first.setdefault(x['stem'],x)
    result['all']=summary(records)
    result['first_per_stem']=summary(list(first.values()))
    q=result['all']['contrasts']
    eq=q['guided_vs_native']['equivalence']['0.25']['inside']
    result['decisions']=dict(guided_equivalence=eq,
        guided_superiority=eq and q['guided_vs_fixed']['positive_lower95'],
        joint_superiority=eq and q['joint_vs_output']['positive_lower95'] and q['joint_vs_fixed']['positive_lower95'])
    return result

DEPTH = 48
N = 32
def _midranks(values):
    # Twice the zero-based midrank. The common factor preserves ordering.
    return [2*sum(v < x for v in values) + values.count(x)-1 for x in values]


def _selection(js, changed):
    assert len(js) == len(changed) == DEPTH
    assert all(0 <= x <= math.log(2)+1e-14 for x in js)
    assert all(type(x) is int and 0 <= x <= 2*N*(DEPTH-i) for i, x in enumerate(changed))
    a, b = _midranks(js), _midranks(changed)
    def pick(values):
        return sorted(sorted(range(DEPTH), key=lambda i: (-values[i], -js[i], i))[:8])
    return {'output':pick(a), 'joint':pick([u+v for u,v in zip(a,b)])}
