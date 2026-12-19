import torch,cache8,int8pack,int8read

def select():
    """Use a verified PyTorch reference when an accelerated path fails its device check."""
    packer,reader=int8pack.pack,int8read.decode
    reports=[]
    for b,n,t in [(8,60,1),(8,99,3),(8,224,11),(1,8192,31),(1,32736,7),(1,8192,33),(1,131072,4096)]:
        def rand(d,h):
            return torch.randn(b,d,h,128,device='cuda',dtype=torch.bfloat16).transpose(1,2)
        k,v,q=rand(n,4),rand(n,4),rand(1,32)
        k[0,0,0]=0
        kt,vt=rand(t,4),rand(t,4)
        pads=(torch.arange(b,device='cuda')*n//(b+1)).int()
        ref=int8pack.reference(k,v)
        item=dict(batch=b,width=n,tail=t)
        try:
            cand=packer(k,v)
            assert all(torch.equal(a,z) for a,z in zip(cand,ref))
        except Exception as e:
            item['pack_fallback']=type(e).__name__+' '+str(e)[:110]
            packer=int8pack.reference
            cand=packer(k,v)
        scale=128**-.5
        a=cache8.reference(q,*ref,kt,vt,pads,scale)
        try:
            y=reader(q,*cand,kt,vt,pads,scale)
            torch.testing.assert_close(y,a,atol=.02,rtol=.02)
        except Exception as e:
            item['read_fallback']=type(e).__name__+' '+str(e)[:110]
            reader=cache8.reference
            y=reader(q,*cand,kt,vt,pads,scale)
        item['max_error']=float((y-a).abs().max())
        reports.append(item)
    return packer,reader,dict(tests=reports,packer=packer.__module__+'.'+packer.__name__,reader=reader.__module__+'.'+reader.__name__)
