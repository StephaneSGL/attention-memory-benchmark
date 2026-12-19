"""Symmetric, per-token INT8 K/V quantization for Qwen3-30B-A3B."""
import torch
import triton
import triton.language as tl


@triton.jit
def _quantize(x):
    peak = tl.max(tl.abs(x), axis=1)
    # Round the scale once, then use that same stored FP16 value in both directions.
    step = tl.div_rn(peak, 127.0)
    step = tl.where(peak == 0., 1., tl.minimum(tl.maximum(step, 5.960464477539063e-8), 65504.))
    scale = step.to(tl.float16)
    u = tl.div_rn(x, scale[:, None].to(tl.float32))
    mag = tl.minimum(tl.abs(u), 127.)
    base = mag.to(tl.int32)
    frac = mag - base.to(tl.float32)
    increment = (frac > 0.5) | ((frac == 0.5) & ((base & 1) != 0))
    code = base + increment.to(tl.int32)
    return tl.where(u < 0., -code, code).to(tl.int8), scale


@triton.jit(do_not_specialize=['n', 'kb', 'kh', 'kt', 'vb', 'vh', 'vt'])
def _pack(K, V, KI, KS, VI, VS, n, kb, kh, kt, kd, vb, vh, vt, vd,
          ROWS: tl.constexpr):
    t = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    h = tl.program_id(1)
    b = tl.program_id(2)
    d = tl.arange(0, 128)
    mask = t < n
    row = (b * 4 + h) * n + t
    dst = row[:, None] * 128 + d[None, :]
    k = tl.load(K + b * kb + h * kh + t[:, None] * kt + d[None, :] * kd,
                mask=mask[:, None], other=0.).to(tl.float32)
    v = tl.load(V + b * vb + h * vh + t[:, None] * vt + d[None, :] * vd,
                mask=mask[:, None], other=0.).to(tl.float32)
    ki, ks = _quantize(k)
    vi, vs = _quantize(v)
    tl.store(KI + dst, ki, mask=mask[:, None])
    tl.store(VI + dst, vi, mask=mask[:, None])
    tl.store(KS + row, ks, mask=mask)
    tl.store(VS + row, vs, mask=mask)


def pack(k, v):
    """Return contiguous INT8 K, FP16 K scales, INT8 V, FP16 V scales."""
    b, g, n, d = k.shape
    assert k.shape == v.shape and g == 4 and d == 128 and b > 0 and n > 0
    assert k.device == v.device and k.dtype == v.dtype == torch.bfloat16
    ki = torch.empty(k.shape, dtype=torch.int8, device=k.device)
    vi = torch.empty_like(ki)
    ks = torch.empty((b, g, n), dtype=torch.float16, device=k.device)
    vs = torch.empty_like(ks)
    _pack[(triton.cdiv(n, 16), g, b)](
        k, v, ki, ks, vi, vs, n, *k.stride(), *v.stride(), 16, num_warps=4)
    return ki, ks, vi, vs


def reference(k, v):
    """Independent PyTorch implementation of the same four-tensor layout."""
    def quantize(x):
        data = x.float()
        peak = data.abs().amax(dim=-1)
        scale = (peak / 127).clamp(min=2**-24, max=65504).masked_fill(peak == 0, 1).half()
        codes = (data / scale.float().unsqueeze(-1)).round().clamp(-127, 127).to(torch.int8)
        return codes.contiguous(), scale.contiguous()
    return (*quantize(k), *quantize(v))
