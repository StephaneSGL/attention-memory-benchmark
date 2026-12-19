"""Run without arguments for the Triton CPU interpreter, or with --compile for SM120."""
import os
import sys
import tempfile
if '--compile' not in sys.argv:
    os.environ['TRITON_INTERPRET'] = '1'
import torch
import triton
import int8pack


def static():
    from triton.compiler import ASTSource
    from triton.backends.compiler import GPUTarget
    fn = int8pack._pack
    types = ['*bf16', '*bf16', '*i8', '*fp16', '*i8', '*fp16'] + ['i32'] * 9 + ['constexpr']
    sig = dict(zip(fn.arg_names, types, strict=True))
    src = ASTSource(fn, signature=sig, constexprs={'ROWS':16})
    kernel = triton.compile(src, target=GPUTarget('cuda', 120, 32),
                            options={'num_warps':4})
    assert kernel.asm['cubin']
    print('SM120 static build, shared bytes',kernel.metadata.shared,
          'cubin bytes',len(kernel.asm['cubin']))


def interpret():
    torch.manual_seed(741)
    torch.set_num_threads(2)
    for b,n in ((1,1),(1,15),(1,16),(1,17),(8,73),(8,224),(1,257)):
        k = torch.randn((b,n,4,128), dtype=torch.bfloat16).transpose(1,2)
        v = torch.randn((b,4,n,256), dtype=torch.bfloat16)[...,::2]
        if n == 16:
            k,v = k.contiguous(),v.contiguous()
        k[0,0,0] = 0.
        v[0,0,0] = 1e-6
        k[0,1,0] = 127.
        ties = [0.5, 1.5, 2.5, 3.5, -0.5, -1.5, -2.5, -3.5, 126.5, -126.5]
        k[0,1,0,:len(ties)] = torch.tensor(ties)
        k[0,2,0] = 1e10
        v[0,3,0] = -1e10
        actual = int8pack.pack(k,v)
        expected = int8pack.reference(k,v)
        for i,(a,e) in enumerate(zip(actual,expected,strict=True)):
            assert a.dtype == e.dtype and a.is_contiguous()
            if i%2:assert torch.isfinite(a).all() and (a > 0).all()
            torch.testing.assert_close(a,e,rtol=0,atol=0)
        assert actual[0][0,1,0,:len(ties)].tolist()==[0,2,2,4,0,-2,-2,-4,126,-126]
        assert actual[1][0,0,0]==1 and torch.count_nonzero(actual[0][0,0,0])==0
        print('exact BF16 input parity',b,n)


if __name__ == '__main__':
    if '--compile' in sys.argv:
        with tempfile.TemporaryDirectory() as temporary:
            os.environ['TRITON_CACHE_DIR'] = temporary
            static()
    else:
        interpret()
