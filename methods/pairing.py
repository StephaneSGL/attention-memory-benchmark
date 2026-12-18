"""Finite tests inspired by R058 §3 and R059 §3. These are not their asymptotic algorithms."""
import math
from collections import Counter
import torch

D=32
START=4
TAU=32.
R=math.log(256)/4
KAPPA=.5

def sign_plan(keys, probes, normalized, trace=False):
    """Empirical exponential kernel for a single block per batch row, float64."""
    k=keys.double()
    def clip(x):
        return x/(x.norm(dim=-1,keepdim=True)/math.sqrt(R)).clamp_min(1.)
    k=clip(k-k.mean(1,keepdim=True))
    q=clip(probes.double())
    gram=(k@k.transpose(1,2)).exp()
    diff=gram[:,::2]-gram[:,1::2]
    g=diff[:,:,::2]-diff[:,:,1::2]
    scores=(k@q.transpose(1,2)).exp()
    v=scores[:,::2]-scores[:,1::2]
    # Directions u include one guard per future pair. Guard j expires before step j.
    n,m,c=v.shape
    z=torch.cat((v,g*.25),2)
    d=[]
    for j in range(m-1,-1,-1):
        col=z[:,j].clone()
        col[:,c:c+j+1]=0.
        d.append(col)
        z=z-g[:,:,j:j+1]*col[:,None,:]/TAU
    d=torch.stack(d[::-1],1)
    energy=KAPPA*(2-g.diagonal(dim1=1,dim2=2)/TAU).unsqueeze(2)*d.square()
    used=energy.cumsum(1)
    rem=-used if normalized else used[:,-1:]-used
    w=rem.exp()
    w[:,:,:c]/=c
    w[:,:,c:]*=math.exp(-TAU/(96*4))/m
    x=torch.zeros_like(z[:,0])
    b=torch.zeros_like(g[:,:,0])
    signs=[]
    debug=[]
    for j in range(m):
        y=x+b[:,j:j+1]*d[:,j]/TAU
        plus=(w[:,j]*(y+d[:,j]).cosh()).sum(-1)
        minus=(w[:,j]*(y-d[:,j]).cosh()).sum(-1)
        s=torch.where(plus<=minus,1.,-1.).double()
        if trace:debug.append(torch.stack([plus,minus],1))
        x=y+s[:,None]*d[:,j]
        b=b+g[:,:,j]*s[:,None]
        signs.append(s)
    signs=torch.stack(signs,1)
    if trace:return signs,torch.stack(debug,1)
    return signs

def compress(q,k,mask,mode,scale):
    b,h,n,d=q.shape
    g=k.size(1)
    count=(n-START)//D
    width=count*D
    pad=n-mask.sum(1)
    # Position is relative to each unpadded input. Incomplete blocks never contribute.
    j=pad[:,None]+START+torch.arange(width,device=q.device)[None,:]
    j=j.clamp_max(n-1)
    valid=pad[:,None]+START+D*(1+torch.arange(count,device=q.device))[None,:] < n
    if mode=='alt':
        sign=(1-2*(torch.arange(D//2,device=q.device)%2)).expand(b,g,count,D//2)
    else:
        keys=k.gather(2,j[:,None,:,None].expand(b,g,width,d)).reshape(-1,D,d)
        probes=q.gather(2,j[:,None,:,None].expand(b,h,width,d)).reshape(b,g,h//g,count,D,d)
        probes=probes[:,:,:,:,3::4].transpose(2,3).reshape(b*g*count,-1,d)
        sign=sign_plan(keys.double()*math.sqrt(scale),probes.double()*math.sqrt(scale),mode!='p58')
        sign=sign.reshape(b,g,count,D//2)
    delta=torch.stack([sign,-sign],-1).float()*valid[:,None,:,None,None]
    shifts=torch.zeros(b,g,n,device=q.device).scatter_add_(2,j[:,None].expand(b,g,width),delta.flatten(2))
    loc=torch.arange(n,device=q.device)[None]-pad[:,None]
    end=pad[:,None]+START+D*((loc-START)//D+1)
    return shifts,end,valid.sum(1)

def read(q,k,v,mask,scale,state,mode):
    b,h,n,d=q.shape
    g,t=k.shape[1:3]
    assert n==1 or n==t
    if mode!='dense' and state is None:
        state=compress(q,k,mask,mode,scale)
    a=q.float().reshape(b,g,h//g*n,d)*scale
    scores=(a@k.float().transpose(-1,-2)).view(b,g,h//g,n,t)
    pos=torch.arange(t-n,t,device=q.device)
    allowed=(pos[:,None]>=torch.arange(t,device=q.device)[None,:])[None]&mask[:,None,:]
    live=mask[:,-n:][:,None,None,:,None]
    scores=scores.masked_fill(~allowed[:,None,None],-torch.inf).masked_fill(~live,0)
    prob=scores.softmax(-1)
    def weighted(p):
        return (p.reshape(b,g,-1,t)@v.float()).view(b,g,h//g,n,d)
    exact=weighted(prob)
    stats=None
    if mode=='dense':
        result=exact
    else:
        shifts,end,blocks=state
        w=shifts.size(-1)
        delta=shifts[:,:,None,:]*(pos[None,:,None]>=end[:,None,:])[:,None]
        delta=torch.nn.functional.pad(delta,(0,t-w))
        altered=prob*(1+delta[:, :,None])
        ratio=altered.sum(-1,keepdim=True)
        result=(exact if mode=='den59' else weighted(altered))/ratio.clamp_min(1e-30)
        if n>1:
            ref=exact[:,:,:,-1].flatten(1)
            err=(result[:,:,:,-1].flatten(1)-ref).norm(dim=1)/ref.norm(dim=1).clamp_min(1.e-12)
            mass=(ratio[:,:,:,-1]-1).abs().flatten(1).mean(1)
            stats=(torch.stack([mass,err,blocks],1),shifts)
    return result.masked_fill(~live,0).reshape(b,h,n,d).transpose(1,2).contiguous().to(q.dtype),state,stats

class Hook:
    def __init__(self,native):
        self.native=native
        self.reset('native',[])
    def reset(self,kind,targets):
        self.kind=kind
        self.targets=set(targets)
        self.calls=Counter()
        self.states={}
        self.diag={}
        self.counters=[]
    def __call__(self,module,query,key,value,attention_mask=None,**kw):
        q,k,v=query,key,value
        idx=int(module.layer_idx)
        self.calls[idx]+=1
        if idx not in self.targets:
            return self.native(module,q,k,v,attention_mask,**kw)
        scale=float(kw.get('scaling') or module.scaling)
        old=self.states.get(idx)
        if self.kind in ['raw','mix']:
            from affine import intervene
            out,state,cnt=intervene(q,k,v,scale,self.mask,'raw',old)
            if self.kind=='mix':
                base=self.native(module,q,k,v,attention_mask,**kw)[0]
                out=torch.lerp(base.float(),out.float(),.10).to(q.dtype)
        else:
            out,state,stats=read(q,k,v,self.mask,scale,old,self.kind)
            if stats is not None:self.diag[idx]=stats
            bad=~torch.isfinite(out).all(-1)
            cnt=torch.stack([bad.flatten(1).sum(1),torch.zeros_like(bad.flatten(1).sum(1))],1)
            out=out.masked_fill(bad[...,None],0)
        self.states[idx]=state
        self.counters.append(cnt)
        return out,None
    def check(self,depth,steps):
        assert self.calls==Counter(dict.fromkeys(range(depth),steps))
        assert set(self.states)==self.targets and len(self.counters)==len(self.targets)*steps
