"""Equivalent full and packed R059 reads after causal prefill."""
from collections import Counter
import math
import weakref
import torch
import torch.nn.functional as F
import pairing

def make_plan(lengths):
    assert min(lengths)>=37
    keep=[n-16*((n-5)//32) for n in lengths]
    return max(keep)

def repack(layer, shifts, mask, width, compact, extra=11):
    """The dense and compact readers share a single log-multiplicity convention."""
    k,v=layer.keys,layer.values
    b,g,n,d=k.shape
    assert k.shape==v.shape and shifts.shape==(b,g,n) and mask.shape==(b,n)
    good=mask[:,None,:] & (shifts>=0)
    bias=(shifts*math.log(2)).masked_fill_(~good,-torch.inf)
    refs=[]
    if compact:
        assert 0<width<n
        # All invalid indices sort to the left. Within each head preserve source order.
        rank=torch.arange(n,device=k.device).expand(b,g,n).masked_fill(~good,-1)
        ix=rank.sort(dim=-1).values[:,:,-width:]
        loc=ix.clamp_min(0)
        bias=bias.gather(2,loc).masked_fill_(ix<0,-torch.inf)
        take=loc[...,None].expand(b,g,width,d)
        refs=[weakref.ref(k),weakref.ref(v)]
        layer.keys=k.gather(2,take).masked_fill_((ix<0)[...,None],0)
        layer.values=v.gather(2,take).masked_fill_((ix<0)[...,None],0)
        assert layer.keys.data_ptr()!=k.data_ptr() and layer.values.data_ptr()!=v.data_ptr()
        assert layer.get_seq_length()==width
    return F.pad(bias,(0,extra),value=0.),refs

def decode(q,k,v,scale,bias):
    b,h,one,d=q.shape
    g,t=k.shape[1:3]
    assert one==1 and h%g==0 and t<=bias.shape[2] and k.shape==v.shape
    a=q.float().reshape(b,g,h//g,d)*scale
    scores=a@k.float().transpose(-1,-2)
    prob=(scores+bias[:,:,None,:t]).softmax(-1)
    return (prob@v.float()).reshape(b,1,h,d).to(q.dtype)

class Tap:
    def __init__(self,native):
        self.native=native
        self.reset([],None)

    def reset(self,targets,mask):
        self.targets=set(targets)
        assert 0 not in self.targets
        self.mask=mask
        self.count=Counter()
        self.shifts={}
        self.bias={}
        self.invalid=[]

    def __call__(self,module,query,key,value,attention_mask=None,**kw):
        q,k,v=query,key,value
        idx=int(module.layer_idx)
        self.count[idx]+=1
        if idx not in self.targets:
            return self.native(module,q,k,v,attention_mask,**kw)
        scale=float(kw.get('scaling') or module.scaling)
        if q.shape[2]>1:
            assert idx not in self.shifts and not self.bias
            out,state,_=pairing.read(q,k,v,self.mask,scale,None,'p59')
            self.shifts[idx]=state[0]
        else:
            assert k.shape[2]==self.bias[idx].shape[-1]-11+self.count[idx]-1
            out=decode(q,k,v,scale,self.bias[idx])
        self.invalid.append((~torch.isfinite(out)).flatten(1).any(1))
        return out,None

    def finalize(self,cache,packed_width,compact):
        assert self.shifts.keys()==self.targets
        refs=[]
        for i in sorted(self.targets):
            self.bias[i],old=repack(cache.layers[i],self.shifts.pop(i),self.mask,packed_width,compact)
            refs.extend(old)
        self.mask=None
        assert all(r() is None for r in refs),'A prefill tensor is still live'
        return len(refs)

def profile(cache,tap,expected,target_width):
    """Count actual underlying KV storages once. Check logical lengths independently."""
    assert cache.get_seq_length()==expected
    seen={}
    affected=0
    for i,layer in enumerate(cache.layers):
        t=target_width if i in tap.targets else expected
        assert layer.get_seq_length()==t,(i,t,layer.get_seq_length())
        for x in (layer.keys,layer.values):
            store=x.untyped_storage()
            assert x.shape[-2]==t and store.nbytes()==x.nbytes and x.element_size()==2
            assert store.data_ptr() not in seen
            seen[store.data_ptr()]=store.nbytes()
            if i in tap.targets:affected+=store.nbytes()
    return dict(kv=sum(seen.values()),selected=affected,
                meta=sum(x.untyped_storage().nbytes() for x in tap.bias.values()))
