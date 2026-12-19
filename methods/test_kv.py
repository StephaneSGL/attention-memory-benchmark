"""CPU checks on artificial tensors only. No weights or natural-language inference."""
import importlib.util
import json
import math
from pathlib import Path
import sys
import torch
from transformers.cache_utils import DynamicCache
import kv
import pairing
if len(sys.argv)>1:
    spec=importlib.util.spec_from_file_location('transformers.pinned_cache',sys.argv[1])
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    DynamicCache=module.DynamicCache

class Layer:
    layer_idx=1
    scaling=1/math.sqrt(16)

def trial(lengths,g=2,r=2):
    b=len(lengths); d=16; h=g*r; n=max(lengths)
    mask=torch.arange(n)[None,:]>=n-torch.tensor(lengths)[:,None]
    width=kv.make_plan(lengths)
    assert width==max(x-16*((x-5)//32) for x in lengths)
    def row(count,heads=g):
        return torch.randn(b,heads,count,d,dtype=torch.bfloat16)
    q,k,v=row(n,h),row(n),row(n)
    cache_a,cache_b=DynamicCache(),DynamicCache()
    full,packed=kv.Tap(None),kv.Tap(None)
    for cache,tap in ((cache_a,full),(cache_b,packed)):
        tap.reset([1],mask)
        cache.update(k,v,0)
        first=tap(Layer,q,*cache.update(k,v,1))[0]
        if tap is full:y=first
        else:assert torch.equal(first,y)
    assert torch.equal(full.shifts[1],packed.shifts[1])
    state=pairing.compress(q,k,mask,'p59',Layer.scaling)
    assert full.finalize(cache_a,width,False)==0
    assert packed.finalize(cache_b,width,True)==2
    assert torch.equal((packed.bias[1][:,:,:width].isfinite()).sum(-1),
          torch.tensor([x-16*((x-5)//32) for x in lengths])[:,None].expand(b,g))
    rec=[kv.profile(cache_a,full,n,n),kv.profile(cache_b,packed,n,width)]
    assert rec[0]['kv']-rec[1]['kv']==4*(n-width)*b*g*d
    maxerr=0.
    for i in range(1,12):
        query,add,val=row(1,h),row(1),row(1)
        mask=torch.cat((mask,torch.ones(b,1,dtype=torch.bool)),1)
        outs=[]
        for cache,tap,w in [(cache_a,full,n),(cache_b,packed,width)]:
            cache.update(add,val,0)
            outs.append(tap(Layer,query,*cache.update(add,val,1))[0])
            assert kv.profile(cache,tap,n+i,w+i)['selected']==b*g*(w+i)*4*d
        l=cache_a.layers[1]
        ref=pairing.read(query,l.keys,l.values,mask,Layer.scaling,state,'p59')[0]
        for x in outs:
            torch.testing.assert_close(x,ref,rtol=.009,atol=.0002)
            maxerr=max(maxerr,(x.float()-ref.float()).abs().max().item())
    return maxerr

if __name__=='__main__':
    torch.manual_seed(187)
    torch.set_num_threads(3)
    with torch.inference_mode():
        errors=[trial([37,68,69,70,100,101,133,132]),trial([37],1,1)]
        x=json.loads((Path(__file__).resolve().parents[1]/'annexes/4-environment.json').read_text())
        for tag,item in x.items():
            for a in range(0,64,8):
                errors.append(trial(item['input_lengths'][a:a+8],1,2))
    print(DynamicCache.__module__, len(errors),'batches, 11 appends each, max absolute BF16 difference',max(errors))
