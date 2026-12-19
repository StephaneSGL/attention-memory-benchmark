"""Offline R059 kernel checks. Use test_tile.py --compile for static SM120 build."""
import os
import sys

if '--compile' not in sys.argv:
    os.environ['TRITON_INTERPRET'] = '1'
import torch
import triton
import tile

import pairing


def static():
    from triton.compiler import ASTSource
    from triton.backends.compiler import GPUTarget
    fn = tile._causal
    types = ['*bf16', '*bf16', '*bf16', '*fp32', '*bf16', 'i32', 'fp32'] + ['i32'] * 11 + ['constexpr'] * 4
    sig = dict(zip(fn.arg_names, types, strict=True))
    for heads, groups in [(64, 8), (32, 8), (32, 4)]:
        src = ASTSource(fn, signature=sig, constexprs={'H': heads, 'R': heads // groups, 'M':64, 'B':64})
        kernel = triton.compile(src, target=GPUTarget('cuda', 120, 32),
                                options={'num_warps':4, 'num_stages':2})
        assert kernel.asm['cubin'] and 'mma.sync' in kernel.asm['ptx']
        assert kernel.metadata.shared <= 99 * 1024
        print('SM120 static build', heads, groups, 'shared bytes', kernel.metadata.shared,
              'cubin bytes', len(kernel.asm['cubin']))


def interpret():
    torch.manual_seed(715)
    scale = 128 ** -0.5
    worst = 0.
    # Includes the first affected token (36), partial tiles and complete tiles.
    for n in (35, 36, 37, 64, 65, 100, 128, 137, 255):
        h, g = (4, 2) if n != 137 else (8, 1)
        q = torch.randn(1, n, h, 128).transpose(1, 2)
        k = torch.randn(1, n, g, 128).transpose(1, 2)
        v = torch.randn(1, g, n, 256)[..., ::2]
        mask = torch.ones(1, n, dtype=torch.bool)
        if n < 36:
            shifts = torch.zeros(1, g, n)
            state = (shifts, torch.zeros((1,n), dtype=torch.long), torch.zeros(1))
        else:
            state = pairing.compress(q, k, mask, 'p59', scale)
            shifts = state[0]
        expected = pairing.read(q, k, v, mask, scale, state, 'p59')[0]
        actual = tile.prefill(q, k, v, shifts, scale)
        assert actual.is_contiguous()
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=2e-5)
        worst = max(worst, (actual - expected).abs().max().item())
    print('CPU Triton interpreter: nine FP32 comparisons, worst absolute error', worst)


if __name__ == '__main__':
    static() if '--compile' in sys.argv else interpret()
