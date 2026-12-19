"""Frozen test splits only. No weights or tasks are updated from benchmark answers."""
from pathlib import Path
import hashlib,json,re
from fetch import fetch,sets
from questions import encode
hashes={'gsm':'ee7b8da9e381df27b9e3f7758a159ab2bdaa4dbaa910546cbbc47e0cb44e4f59','arc':'62f03257e737aed263f55c6abf87c7bb0028a44a6bdd2a26eb1279eb42c1d1e9'}
B=24
def sha(x):
    return hashlib.sha256(json.dumps(x,separators=(',',':')).encode()).hexdigest()
def get_rows(t):
    import pyarrow.parquet as pq
    file,h=fetch(t)
    assert h==hashes[t]
    rows=pq.read_table(file).to_pylist()
    assert len(rows)=={'gsm':1319,'arc':1172}[t]
    return rows

def examples(tok,t):
    rows=get_rows(t)
    prompts=[];targets=[]
    for i,r in enumerate(rows):
        if t=='gsm':
            p=r['question'].strip()+'\nGive only the final integer. Do not write units, punctuation or a solution.'
            y=str(int(r['answer'].rsplit('####',1)[1].strip().replace(',','')))
        else:
            c=r['choices'];assert r['answerKey'] in c['label']
            y='ABCDE'[c['label'].index(r['answerKey'])]
            p=r['question'].strip()+'\n'+'\n'.join('ABCDE'[j]+'. '+v.strip() for j,v in enumerate(c['text']))+'\nGive only the letter of the best answer.'
        prompts.append(encode(tok,'q30',p))
        targets.append(y)
    order=sorted(range(len(rows)),key=lambda i:(len(prompts[i]),i))
    bridge=tok.encode('Answer:',add_special_tokens=False)
    assert len(bridge)==2 and tok.decode(bridge)=='Answer:'
    return prompts,targets,order,bridge
def grade(t,text,stop,expected):
    a=text.strip()
    if not stop:return False
    if t=='arc':return a.upper()==expected
    if re.fullmatch(r'-?[0-9]{1,3}(?:,[0-9]{3})+',a):a=a.replace(',','')
    return a==expected

def signatures(tok):
    out={}
    for t in sets:
        p,y,order,bridge=examples(tok,t)
        out[t]=dict(count=len(p),min=min(map(len,p)),max=max(map(len,p)),order=sha(order),bridge=bridge,ids=sha(p),labels=sha(y))
    return out
