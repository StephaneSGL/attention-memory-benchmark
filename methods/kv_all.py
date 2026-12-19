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

def fast_decode(q,k,v,scale,bias):
    b,h,one,d=q.shape
    g,t=k.shape[1:3]
    assert one==1 and h%g==0 and t<=bias.shape[2] and k.shape==v.shape
    # Fold the group of query heads into the SDPA query axis, with no KV repetition.
    assert bias.dtype==q.dtype==k.dtype==v.dtype
    a=q.reshape(b,g,h//g,d)
    out=F.scaled_dot_product_attention(a,k,v,attn_mask=bias[:,:,None,:t],
                 scale=scale,is_causal=False,dropout_p=0.)
    return out.reshape(b,1,h,d)

class Tap:
    def __init__(self,native):
        self.native=native
        self.reset(None,False,None,0,False)
    def reset(self,cache,packed,mask,width,long):
        self.cache=cache
        self.packed=packed
        self.mask=mask
        self.width=width
        self.long=long
        self.count=Counter()
        self.bias={}
        self.old=[]
    def __call__(self,module,query,key,value,attention_mask=None,**kw):
        q,k,v=query,key,value
        idx=int(module.layer_idx)
        self.count[idx]+=1
        if not self.packed:
            return self.native(module,q,k,v,attention_mask,**kw)
        scale=float(kw.get('scaling') or module.scaling)
        if q.shape[2]>1:
            assert idx not in self.bias and self.count[idx]==1
            if self.long:
                from tile import prefill
                shifts=pairing.compress(q,k,self.mask,'p59',scale)[0]
                out=prefill(q,k,v,shifts,scale)
            else:
                out,state,_=pairing.read(q,k,v,self.mask,scale,None,'p59')
                shifts=state[0]
            layer=self.cache.layers[idx]
            assert layer.keys.data_ptr()==k.data_ptr() and layer.values.data_ptr()==v.data_ptr()
            self.bias[idx],refs=repack(layer,shifts,self.mask,self.width,True,extra=32)
            if self.long:self.bias[idx]=self.bias[idx].to(q.dtype)
            self.old.extend(refs)
        else:
            assert k.shape[2]==self.width+self.count[idx]-1
            reader=fast_decode if self.long else decode
            out=reader(q,k,v,scale,self.bias[idx])
        return out,None

def profile(cache,tap,expected,depth):
    assert cache.get_seq_length()==expected and len(cache.layers)==depth
    assert len(tap.bias)==depth*int(tap.packed)
    assert len(tap.old)==2*depth*int(tap.packed) and all(r() is None for r in tap.old)
    seen=set()
    size=0
    for layer in cache.layers:
        assert layer.get_seq_length()==expected
        for x in (layer.keys,layer.values):
            store=x.untyped_storage()
            assert x.shape[-2]==expected and store.nbytes()==x.nbytes and x.element_size()==2
            assert store.data_ptr() not in seen
            seen.add(store.data_ptr())
            size+=store.nbytes()
    return dict(kv=size,meta=sum(x.untyped_storage().nbytes() for x in tap.bias.values()),
                width=expected,freed=len(tap.old),layers=depth)
