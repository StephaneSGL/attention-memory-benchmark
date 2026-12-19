"""Exploratory paired diagnostic on the five compressed cache policies in study 7."""
from pathlib import Path
from statistics import mean,variance
import json,math
from analyze import read_trials
HERE=Path(__file__).parent
records,_=read_trials()
def calculate(endpoint):
    all_rows=[]
    for (split,batch,pos),r in records.items():
        comp=[v for k,v in r.items() if k!='native']
        assert len(comp)==5
        lo=min(v['flips'] for v in comp)
        hi=max(v['flips'] for v in comp)
        x=[v[endpoint] for v in comp if v['flips']==lo]
        y=[v[endpoint] for v in comp if v['flips']==hi]
        all_rows.append((split,mean(x),mean(y),mean(v[endpoint] for v in comp),int(len(x)>1),r['fixed'][endpoint],r['guided'][endpoint],r['native'][endpoint]))
    out={}
    for s in ('arc','gsm','all'):
        rows=[row for row in all_rows if s=='all' or row[0]==s]
        n=len(rows)
        report={'n':n,'tied_minimum':sum(q[4] for q in rows)}
        for i,k in ((1,'fewest_changes'),(2,'most_changes'),(3,'uniform_policy')):
            report[k+'_pct']=100*mean(r[i] for r in rows)
        for i,k in [(2,'most'),(3,'uniform'),(5,'fixed'),(6,'guided'),(7,'native')]:
            d=[r[1]-r[i] for r in rows]
            blocks=[[r[1]-r[i] for r in rows if r[0]==label] for label in sorted({r[0] for r in rows})]
            mu=100*mean(d)
            err=1.959963984540054*100*math.sqrt(sum(len(b)*variance(b) for b in blocks))/n
            report['fewest_minus_'+k]=dict(delta_pp=mu,approximate95_pp=[mu-err,mu+err],
                positive=sum(x>0 for x in d),negative=sum(x<0 for x in d))
        out[s]=report
    return out
out={k:calculate(k) for k in ('correct','leading_correct')}
(HERE/'routing.json').write_text(json.dumps(out,indent=2))
for k,v in out.items():print(k,v['all'])
