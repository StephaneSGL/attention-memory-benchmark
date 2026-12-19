"""Offline checks for Qwen3 INT8 cache decoding, optionally pass --compile for SM120."""
import os
import sys
import tempfile
if '--compile' not in sys.argv:
    os.environ['TRITON_INTERPRET']='1'
else:
    tempdir=tempfile.TemporaryDirectory()
    os.environ['TRITON_CACHE_DIR']=tempdir.name
import torch
import triton
import int8read

def compile_sm120():
    from triton.compiler import ASTSource
    from triton.backends.compiler import GPUTarget
    for splits in (1, 2, 4, 128):
        for fn, types, warps in [
            (int8read._partial, ['*bf16', '*i8', '*fp16', '*i8', '*fp16', '*bf16', '*bf16',
                                 '*i32', '*fp32', 'i32', 'i32', 'fp32'] + ['i32'] * 8, 2),
            (int8read._merge, ['*fp32', '*bf16'], 4 if splits >= 32 else 1)]:
            sig=dict(zip(fn.arg_names, types+['constexpr'],strict=True))
            src=ASTSource(fn,signature=sig,constexprs={'SPLITS':splits})
            result=triton.compile(src,target=GPUTarget('cuda',120,32),options={'num_warps':warps,'num_stages':2})
            assert result.asm['cubin'] and result.metadata.shared < 99*1024
            if fn == int8read._partial:
                assert 'mma.sync' in result.asm['ptx']
            print('SM120 static compile',fn.__name__,splits,'smem',result.metadata.shared,
                  'cubin bytes',len(result.asm['cubin']))

def run(b,n,t):
    q = torch.randn(b, 32, 3, 128)[:, :, -1:, :]
    k,v = [torch.randint(-127,128,(b,4,n,128),dtype=torch.int8) for _ in range(2)]
    ks,vs = [(torch.rand(b,4,n)*.02+.003).half() for _ in range(2)]
    kt = torch.randn(b,4,32,128)[:,:,:t,:]
    vt = torch.randn(b,t,4,128).transpose(1,2)
    pads = torch.tensor([0,n,n-1,31,20,n//2,n//3,3][:b],dtype=torch.int32)
    scale=128**-.5
    output=int8read.decode(q,k,ks,v,vs,kt,vt,pads,scale)
    key=torch.cat((k.float()*ks[...,None],kt),2)
    val=torch.cat((v.float()*vs[...,None],vt),2)
    logits=(q.reshape(b,4,8,128)@key.transpose(-1,-2))*scale
    logits.masked_fill_(torch.arange(n+t)[None,None,None,:] < pads[:,None,None,None],-torch.inf)
    ref=(logits.softmax(-1)@val).reshape(b,1,32,128)
    assert output.shape == ref.shape and output.is_contiguous()
    torch.testing.assert_close(output,ref,rtol=1e-5,atol=1e-5)
    print('FP32 interpreter',b,n,t,'max err',float((output-ref).abs().max()),flush=True)

if __name__=='__main__':
    if '--compile' in sys.argv:compile_sm120()
    else:
        torch.set_num_threads(2)
        torch.manual_seed(840)
        for args in [(8,60,1),(8,99,13),(8,224,31),(1,8192,17),(1,32736,31)]:run(*args)
