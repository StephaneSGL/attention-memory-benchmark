"""Lossy storage of every original position in the selected layers. No edits to the MoE itself."""
import weakref
from collections import Counter
import torch
from transformers.cache_utils import DynamicLayer
import int8read,int8pack

def reference(q,ki,ks,vi,vs,kt,vt,pads,scale):
    b,g,n,d=ki.shape
    k=torch.cat([ki.float()*ks.float().unsqueeze(-1),kt.float()],2)
    v=torch.cat([vi.float()*vs.float().unsqueeze(-1),vt.float()],2)
    a=q.float().reshape(b,g,8,d)
    logits=(a@k.transpose(-1,-2))*scale
    bad=torch.arange(k.shape[2],device=k.device)[None,:]<pads[:,None]
    p=logits.masked_fill_(bad[:,None,None,:],float('-inf')).softmax(-1)
    return (p@v).reshape(b,1,32,d).to(q.dtype)

class Prefix(DynamicLayer):
    _layer_type=None
    """The BF16 fields contain only appends. Report the full length to the causal mask."""
    def __init__(self,data):
        super().__init__()
        self.data=data
        self.n=data[0].shape[2]
        self.keys=data[0].new_empty((*data[0].shape[:2],0,128),dtype=torch.bfloat16)
        self.values=torch.empty_like(self.keys)
        self.is_initialized=True
        self.device=self.keys.device
        self.dtype=self.keys.dtype
    def get_seq_length(self):
        return self.n+self.keys.shape[2]

def route(output):
    return output[2].detach(),output[1].detach()
def compare(a,b):
    # Input shapes: [layers, token positions, 8].
    idx,x=a
    alt,y=b
    assert idx.shape==alt.shape==x.shape==y.shape and idx.shape[-1]==8
    shared=(idx[...,None]==alt[...,None,:]).any(-1).sum(-1)
    def mass(i,j):
        return torch.zeros((*j.shape[:-1],128),device=j.device).scatter_(-1,i.long(),j.float())
    tv=(mass(idx,x)-mass(alt,y)).abs().sum(-1)*.5
    return dict(observations=idx.shape[1],set_flips=(shared<8).sum(1).tolist(),
                slots_lost=(8-shared).sum(1).tolist(),top1=(idx[...,0]!=alt[...,0]).sum(1).tolist(),
                tv=tv.sum(1).tolist())

def combine(d):
    assert set(d)==set(range(48))
    return tuple(torch.stack([torch.cat([pair[j] for pair in d[i]],dim=0) for i in range(48)]) for j in range(2))

class GateProbe:
    def __init__(self,layers,shadow=False):
        self.layers=layers
        self.shadow=shadow
        self.handles=[]
        self.ref={}
        self.alt={}
        self.x=None
    def __enter__(self):
        def remember(module,inputs):
            self.x=inputs[0]
        for i,layer in enumerate(self.layers):
            def record(module,inputs,out,i=i):
                self.ref.setdefault(i,[]).append(route(out))
            self.handles.append(layer.mlp.gate.register_forward_hook(record))
            if self.shadow:self.handles.append(layer.input_layernorm.register_forward_pre_hook(remember))
        return self
    def observe(self,i,out):
        layer=self.layers[i]
        projected=layer.self_attn.o_proj(out.reshape(self.x.shape[0],1,-1).contiguous())
        h=layer.post_attention_layernorm(self.x+projected)
        self.alt.setdefault(i,[]).append(route(layer.mlp.gate.forward(h)))
    def __exit__(self,*args):
        for h in self.handles:h.remove()
        self.x=None

class Tap:
    def __init__(self,native,packer,reader):
        self.native=native
        self.pack=packer
        self.read=reader
        self.reset(None,(),None,0)
    def reset(self,cache,selected,pads,width,calibration=None):
        self.cache=cache
        self.selected=set(selected)
        self.pads=pads
        self.width=width
        self.probe=calibration
        self.shadow={}
        self.old=[]
        self.count=Counter()
    def __call__(self,module,query,key,value,attention_mask=None,**kw):
        q,k,v=query,key,value
        idx=int(module.layer_idx)
        self.count[idx]+=1
        scale=float(kw.get('scaling') or module.scaling)
        if q.shape[2]>1:
            res=self.native(module,q,k,v,attention_mask,**kw)
            if self.probe is not None:
                self.shadow[idx]=self.pack(k,v)
            elif idx in self.selected:
                layer=self.cache.layers[idx]
                assert layer.keys.data_ptr()==k.data_ptr() and layer.values.data_ptr()==v.data_ptr()
                self.old.extend([weakref.ref(k),weakref.ref(v)])
                self.cache.layers[idx]=Prefix(self.pack(k,v))
            return res
        if self.probe is not None:
            out=self.read(q,*self.shadow[idx],k[:,:,self.width:],v[:,:,self.width:],self.pads,scale)
            self.probe.observe(idx,out)
        elif idx in self.selected:
            assert k.shape[2]==self.count[idx]-1
            return self.read(q,*self.cache.layers[idx].data,k,v,self.pads,scale),None
        return self.native(module,q,k,v,attention_mask,**kw)

def profile(cache,tap,expected,depth):
    assert cache.get_seq_length()==expected and len(cache.layers)==depth
    assert len(tap.old)==len(tap.selected)*2 and all(r() is None for r in tap.old)
    seen=set()
    def size(x):
        if not x.numel():return 0
        st=x.untyped_storage()
        assert st.data_ptr() not in seen and st.nbytes()==x.nbytes
        seen.add(st.data_ptr())
        return st.nbytes()
    quant=scales=bf=0
    for i,layer in enumerate(cache.layers):
        assert layer.get_seq_length()==expected
        assert layer.keys.dtype==layer.values.dtype==torch.bfloat16
        assert (i in tap.selected)==isinstance(layer,Prefix)
        if i in tap.selected:
            ki,ks,vi,vs=layer.data
            assert ki.dtype==vi.dtype==torch.int8 and ks.dtype==vs.dtype==torch.float16
            assert ki.shape[2]==vi.shape[2]==tap.width
            quant+=size(ki)+size(vi)
            scales+=size(ks)+size(vs)
        bf+=size(layer.keys)+size(layer.values)
    meta=size(tap.pads) if tap.selected else 0
    return dict(bf16=bf,int8=quant,scales=scales,meta=meta,total=bf+quant+scales+meta,
                width=expected,freed=len(tap.old),layers=depth)
