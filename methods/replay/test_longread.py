"""Offline tail tests. Use --compile for SM120 and --prior PATH to check an old reader."""
import argparse
import importlib.util
import os
import sys
import tempfile

if '--compile' not in sys.argv:
    os.environ['TRITON_INTERPRET'] = '1'
else:
    tempdir = tempfile.TemporaryDirectory()
    os.environ['TRITON_CACHE_DIR'] = tempdir.name

import torch
import triton
import int8read

def compile_sm120():
    from triton.compiler import ASTSource
    from triton.backends.compiler import GPUTarget
    for splits in (1, 2, 4, 8, 16, 32, 64, 128):
        for fn, types, warps in [
            (int8read._partial, ['*bf16', '*i8', '*fp16', '*i8', '*fp16', '*bf16', '*bf16',
                                 '*i32', '*fp32', 'i32', 'i32', 'fp32'] + ['i32'] * 8, 2),
            (int8read._merge, ['*fp32', '*bf16'], 4 if splits >= 32 else 1)]:
            sig = dict(zip(fn.arg_names, types+['constexpr'], strict=True))
            src = ASTSource(fn, signature=sig, constexprs={'SPLITS':splits})
            result = triton.compile(src, target=GPUTarget('cuda',120,32), options={'num_warps':warps,'num_stages':2})
            assert result.asm['cubin'] and result.metadata.shared < 99*1024
            if fn == int8read._partial:
                assert 'mma.sync' in result.asm['ptx']
            print('SM120 static compile', fn.__name__, splits, 'smem', result.metadata.shared,
                  'cubin bytes', len(result.asm['cubin']), flush=True)

def inputs(b,n,t):
    q = torch.randn(b, 32, 3, 128)[:, :, -1:, :]
    k,v = [torch.randint(-127,128,(b,4,n,128),dtype=torch.int8) for _ in range(2)]
    ks,vs = [(torch.rand(b,4,n)*.02+.003).half() for _ in range(2)]
    kt = torch.randn(b,4,t+1,128)[:,:,:t,:]
    vt = torch.randn(b,t,4,128).transpose(1,2)
    pads = torch.tensor([0,n,n-1,min(n,31),min(n,20),n//2,n//3,min(3,n)][:b],dtype=torch.int32)
    return q,k,ks,v,vs,kt,vt,pads,128**-.5

def oracle(q,k,ks,v,vs,kt,vt,pads,scale):
    # Evaluate one KV head at a time to keep the 131072-token oracle small.
    b,_,n,_=k.shape
    mask=torch.arange(n+kt.shape[2])[None,None,:] < pads[:,None,None]
    groups=[]
    for g in range(4):
        key=torch.cat((k[:,g].float()*ks[:,g,:,None], kt[:,g]),1)
        val=torch.cat((v[:,g].float()*vs[:,g,:,None], vt[:,g]),1)
        logits=(q[:,8*g:8*(g+1),0]@key.transpose(-1,-2))*scale
        groups.append(logits.masked_fill(mask,-torch.inf).softmax(-1)@val)
    return torch.cat(groups,1).unsqueeze(1)

def run(b,n,t,prior=None):
    args=inputs(b,n,t)
    output=int8read.decode(*args)
    expected=oracle(*args)
    assert output.shape == expected.shape and output.is_contiguous()
    torch.testing.assert_close(output,expected,rtol=1e-5,atol=1e-5)
    matched = prior is not None and t<=32
    if matched:
        assert torch.equal(output,prior.decode(*args))
    print('FP32 interpreter',b,n,t,'max err',float((output-expected).abs().max()),
          'short path exact' if matched else '',flush=True)

def reject():
    for n,t in ((0,1),(1,0),(1,4097),(131073,1)):
        try:
            int8read.decode(*inputs(1,n,t))
        except AssertionError:
            continue
        raise AssertionError(('accepted invalid prefix or tail', n,t))

def newest():
    # The final token of the last partial tile must be attended exactly once.
    for t in (33,65,257,4095,4096):
        args=inputs(2,7,t)
        q,k,ks,v,vs,kt,vt,pads,scale=args
        q.fill_(1)
        k.zero_()
        kt.zero_()
        kt[:,:,-1,:].fill_(4.)
        vt[:,:,-1,:].fill_(3.)
        out=int8read.decode(*args)
        torch.testing.assert_close(out,torch.full_like(out,3.),rtol=1e-6,atol=1e-6)
    print('Newest position and tail boundary checks passed', flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--compile',action='store_true')
    p.add_argument('--prior')
    opt=p.parse_args()
    if opt.compile:
        compile_sm120()
    else:
        prior=None
        if opt.prior:
            spec=importlib.util.spec_from_file_location('short_read',opt.prior)
            prior=importlib.util.module_from_spec(spec)
            spec.loader.exec_module(prior)
        torch.set_num_threads(2)
        torch.manual_seed(840)
        reject()
        for b,n,t in [(1,1,1),(8,60,1),(8,99,13),(8,224,31),(1,8192,17),(1,32736,31),
                      (8,129,32),(8,130,33),(2,1,63),(2,64,64),(8,65,65),
                      (2,1,1024),(2,39,4096),(1,8192,257),(1,32736,1025),
                      (1,131072,4096)]:
            run(b,n,t,prior)
        newest()
