"""Causal attention intervention on post-RoPE Q/K. No model or job loading."""
from collections import Counter
import math
import torch

LENGTHS=(128,422,1024,4096,8192)


def offset(mu):
    return ((47-14*mu)/38).clamp_min(97/64)


def intervene(q,k,v,scale,mask,kind,old=None):
    """Use a causal prefill and then update only sufficient statistics in decode."""
    b,h,n,d=q.shape
    g,s=k.shape[1:3]
    assert h%g==0 and k.shape==v.shape and mask.shape==(b,s)
    assert n==s or n==1
    r=h//g
    query=q.float().reshape(b,g,r*n,d)
    live=mask[:,-n:][:,None,None,:,None]
    state=None
    if n==s or kind=='dense':
        keys,vals=k.float(),v.float()
        raw=((query*scale)@keys.transpose(-1,-2)).view(b,g,r,n,s)
        count=mask.long().cumsum(-1)[:,-n:][:,None,None,:,None].clamp_min(1)
        allowed=mask[:,None,None,None,:]
        if n>1:
            allowed=allowed & torch.ones(n,s,dtype=torch.bool,device=q.device).tril()
        if kind=='dense':
            score=raw.masked_fill(~allowed,-torch.inf)
            # Padded query rows see no keys. Replace their logits before softmax.
            weights=score.masked_fill(~live,0).softmax(-1)
            y=(weights.reshape(b,g,r*n,s)@vals).view(b,g,r,n,d)
            den=torch.ones_like(y[...,:1])
        else:
            assert old is None and kind in ('raw','guard')
            total=raw.masked_fill(~allowed,0).sum(-1,keepdim=True)
            a=offset(total/count)
            keys=keys.masked_fill(~mask[:,None,:,None],0)
            vals=vals.masked_fill(~mask[:,None,:,None],0)
            maxk=None
            if kind=='guard':
                prefix=keys.norm(dim=-1).cummax(-1).values
                guard=q.float().norm(dim=-1).reshape(b,g,r,n,1)*prefix[:,:,None,:,None]*scale+1/256
                a=torch.maximum(a,guard)
                maxk=prefix[:,:,-1].clone()
            weights=(raw+a).masked_fill(~allowed,0)
            den=total+count*a
            y=(weights.reshape(b,g,r*n,s)@vals).view(b,g,r,n,d)/den
            state=(keys.sum(2),vals.sum(2),keys.transpose(-1,-2)@vals,maxk,s)
    else:
        ks,vs,x,maxk,previous=old
        assert previous+1==s
        newk=k[:,:,-1,:].float()
        newv=v[:,:,-1,:].float()
        ks.add_(newk)
        vs.add_(newv)
        x.addcmul_(newk.unsqueeze(-1),newv.unsqueeze(-2))
        count=mask.sum(-1).view(b,1,1,1,1)
        total=((query*scale)@ks.unsqueeze(-1)).unsqueeze(-1)
        a=offset(total/count)
        if kind=='guard':
            maxk=torch.maximum(maxk,newk.norm(dim=-1))
            safety=query.norm(dim=-1)*maxk.unsqueeze(-1)*scale+1/256
            a=torch.maximum(a,safety[:,:,:,None,None])
        den=total+count*a
        y=(((query*scale)@x).unsqueeze(-2)+a*vs[:,:,None,None,:])/den
        state=(ks,vs,x,maxk,s)
    y=torch.where(live,y,0).to(q.dtype)
    bad=~torch.isfinite(y).all(dim=-1,keepdim=True)
    stats=torch.stack([bad.flatten(1).sum(1),((den<=0)&live).flatten(1).sum(1)],dim=1)
    # A nonfinite result invalidates the corresponding example. Preserve the rest of the batch.
    out=y.masked_fill(bad,0).reshape(b,h,n,d).transpose(1,2).contiguous()
    return out,state,stats


def read_error(q,k,v,ref,scale):
    """Final query only. Use its actual native activation for each prefix."""
    _,h,_,d=q.shape
    g,t=k.shape[1:3]
    query=q.float().reshape(g,h//g,d)
    keys=k[0].float()
    vals=v[0].float()
    scores=(query*scale).bmm(keys.transpose(1,2))
    total=scores.sum(-1,keepdim=True)
    a=offset(total/t)
    high=keys.norm(dim=-1).amax(1)[:,None,None]
    safe=torch.maximum(a,query.norm(dim=-1,keepdim=True)*high*scale+1/256)
    def rel(w):
        y=w.bmm(vals).reshape_as(ref)
        return (y-ref).norm()/ref.norm().clamp_min(1.e-12)
    return torch.stack([rel(scores.softmax(-1)),rel((scores+a)/(total+t*a)),
                        rel((scores+safe)/(total+t*safe)),scores.abs().max(),
                        (scores+a<0).float().mean(),(total/t+a).abs().min()])


class Hook:
    def __init__(self,native):
        self.native=native
        self.reset('native',())

    def reset(self,kind,targets):
        self.kind=kind
        self.targets=set(targets)
        self.calls=Counter()
        self.states={}
        self.counters=[]
        self.mask=None
        self.diag={}
        self.long={}
        self.samples=None

    def __call__(self,module,query,key,value,attention_mask=None,**kw):
        q,k,v=query,key,value
        idx=int(module.layer_idx)
        scale=float(kw.get('scaling') or module.scaling)
        self.calls[idx]+=1
        if idx in self.targets:
            out,state,cnt=intervene(q,k,v,scale,self.mask,self.kind,self.states.get(idx))
            self.counters.append(cnt)
            self.states[idx]=state
            return out,None
        result=self.native(module,q,k,v,attention_mask,**kw)
        if self.kind=='diagnostic':
            from diagnostic import inspect_layer
            self.diag[idx]=inspect_layer(q,k,v,result[0],scale)
        if self.kind=='long':
            assert q.shape[0]==1 and q.shape[-2]==max(LENGTHS)
            self.long[idx]=torch.stack([read_error(q[:,:,t-1:t],k[:,:,:t],v[:,:,:t],
                                                  result[0][:,t-1].float(),scale) for t in LENGTHS])
            if idx==0:
                self.samples=(q.clone(),k.clone(),v.clone(),scale)
        return result

    def check(self,depth,steps):
        assert self.calls==Counter(dict.fromkeys(range(depth),steps)),(self.calls,depth,steps)
        assert set(self.states)==self.targets and len(self.counters)==len(self.targets)*steps
