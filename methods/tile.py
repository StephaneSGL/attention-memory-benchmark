"""Blockwise R059 causal prefill for one unpadded sequence (128-dim GQA)."""
import torch
import triton
import triton.language as tl


@triton.jit
def _causal(Q, K, V, S, Out, n, scale,
            qh, qt, qd, kh, kt, kd, vh, vt, vd, sh, st,
            H: tl.constexpr, R: tl.constexpr, M: tl.constexpr, B: tl.constexpr):
    # A query tile attends to all preceding K/V tiles and itself.
    head = tl.program_id(1)
    group = head // R
    start = tl.program_id(0) * M
    i = start + tl.arange(0, M)
    d = tl.arange(0, 128)
    q = tl.load(Q + head * qh + i[:, None] * qt + d[None, :] * qd,
                mask=i[:, None] < n, other=0.)
    max_score = tl.full([M], -float("inf"), tl.float32)
    total = tl.full([M], 0., tl.float32)
    acc = tl.full([M, 128], 0., tl.float32)
    # Represent scores in log2 units. Multiplicity two adds exactly one.
    log_scale = scale * 1.4426950408889634
    for block in range(0, start + M, B):
        j = block + tl.arange(0, B)
        k = tl.load(K + group * kh + d[:, None] * kd + j[None, :] * kt,
                    mask=j[None, :] < n, other=0.)
        s = tl.load(S + group * sh + j * st, mask=j < n, other=0.)
        a = tl.dot(q, k, input_precision="ieee") * log_scale
        bias = tl.where(s < 0., -float("inf"), s)
        if block + B + 32 <= start:
            a = a + tl.where(j >= 4, bias, 0.)[None, :]
        else:
            # The first four keys and the query's current block stay dense.
            # For j >= 4 the first affected i is 4 + 32 * (1 + (j-4)//32).
            end = 4 + ((j + 28) // 32) * 32
            apply = (j[None, :] >= 4) & (i[:, None] >= end[None, :])
            a = a + tl.where(apply, bias[None, :], 0.)
            a = tl.where((j[None, :] <= i[:, None]) & (j[None, :] < n), a, -float("inf"))
        peak = tl.maximum(max_score, tl.max(a, 1))
        rescale = tl.exp2(max_score - peak)
        prob = tl.exp2(a - peak[:, None])
        total = total * rescale + tl.sum(prob, 1)
        v = tl.load(V + group * vh + j[:, None] * vt + d[None, :] * vd,
                    mask=j[:, None] < n, other=0.)
        acc = tl.dot(prob.to(v.dtype), v, acc * rescale[:, None], input_precision="ieee")
        max_score = peak
    loc = (i[:, None] * H + head) * 128 + d[None, :]
    tl.store(Out + loc, acc / total[:, None], mask=i[:, None] < n)


def prefill(q, k, v, shifts, scale):
    """Match the R059 pair weights via an online softmax, with FP32 accumulators."""
    b, h, n, d = q.shape
    g = k.size(1)
    assert b == 1 and d == 128 and g > 0 and h % g == 0 and 0 < n <= 131072
    assert k.shape == v.shape == (1, g, n, d) and shifts.shape == (1, g, n)
    assert q.dtype == k.dtype == v.dtype and q.dtype in (torch.bfloat16, torch.float32)
    assert q.device == k.device == v.device == shifts.device
    out = torch.empty((1, n, h, d), device=q.device, dtype=q.dtype)
    _causal[(triton.cdiv(n, 64), h)](
        q, k, v, shifts, out, n, float(scale),
        *q.stride()[1:], *k.stride()[1:], *v.stride()[1:], *shifts.stride()[1:],
        h, h // g, 64, 64, num_warps=4, num_stages=2)
    return out
