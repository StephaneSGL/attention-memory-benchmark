"""One-token GQA attention over a row-scaled INT8 prefix and a BF16 append-only tail."""
import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['n', 't', 'kb', 'kg', 'kt', 'vb', 'vg', 'vt'],
            do_not_specialize_on_alignment=['n', 't', 'kb', 'kg', 'kt', 'vb', 'vg', 'vt'])
def _partial(Q, KI, KS, VI, VS, KT, VT, PADS, Part,
             n, t, scale, qb, qh, kb, kg, kt, vb, vg, vt, SPLITS: tl.constexpr):
    # Each query group owns eight heads. Pad to 16 rows for tensor-core MMA.
    split = tl.program_id(0)
    bg = tl.program_id(1)
    b, g = bg // 4, bg % 4
    h = tl.arange(0, 16)
    d = tl.arange(0, 128)
    q = tl.load(Q + b * qb + (8 * g + h[:, None]) * qh + d[None, :],
                mask=h[:, None] < 8, other=0.)
    pad = tl.load(PADS + b)
    log_scale = scale * 1.4426950408889634
    # Finite initial peak avoids (-inf)-(-inf) on fully padded splits.
    peak = tl.full((16,), -3.4e38, tl.float32)
    total = tl.full((16,), 0., tl.float32)
    acc = tl.full((16, 128), 0., tl.float32)
    for start in range(split * 64, n, SPLITS * 64):
        j = start + tl.arange(0, 64)
        ok = (j >= pad) & (j < n)
        row = bg * n + j
        k = tl.load(KI + row[:, None] * 128 + d[None, :], mask=ok[:, None], other=0).to(q.dtype)
        ks = tl.load(KS + row, mask=ok, other=0.).to(tl.float32)
        logits = tl.dot(q, tl.trans(k), input_precision="ieee") * (ks * log_scale)[None, :]
        logits = tl.where(ok[None, :], logits, -float('inf'))
        m = tl.maximum(peak, tl.max(logits, 1))
        alpha = tl.exp2(peak - m)
        p = tl.exp2(logits - m[:, None])
        total = total * alpha + tl.sum(p, 1)
        v = tl.load(VI + row[:, None] * 128 + d[None, :], mask=ok[:, None], other=0).to(q.dtype)
        vs = tl.load(VS + row, mask=ok, other=0.).to(tl.float32)
        acc = tl.dot((p * vs[None, :]).to(q.dtype), v, acc * alpha[:, None], input_precision="ieee")
        peak = m

    # Disjoint 32-token tiles. For t<=32 only split zero gets the original tile.
    for start2 in range(split * 32, t, SPLITS * 32):
        u = start2 + tl.arange(0, 32)
        k2 = tl.load(KT + b*kb + g*kg + u[:, None]*kt + d[None, :], mask=u[:, None] < t, other=0.)
        logits2 = tl.dot(q, tl.trans(k2), input_precision="ieee") * log_scale
        logits2 = tl.where(u[None, :] < t, logits2, -float('inf'))
        m2 = tl.maximum(peak, tl.max(logits2, 1))
        alpha2 = tl.exp2(peak - m2)
        p2 = tl.exp2(logits2 - m2[:, None])
        total = total * alpha2 + tl.sum(p2, 1)
        v2 = tl.load(VT + b*vb + g*vg + u[:, None]*vt + d[None, :], mask=u[:, None] < t, other=0.)
        acc = tl.dot(p2.to(q.dtype), v2, acc * alpha2[:, None], input_precision="ieee")
        peak = m2

    # Keep the numerator and both normalizers in FP32 through the reduction.
    base = Part + (bg * 8 * SPLITS + split) * 130
    offs = h * SPLITS * 130
    tl.store(base + offs[:, None] + d[None, :], acc, mask=h[:, None] < 8)
    tl.store(base + offs + 128, peak, mask=h < 8)
    tl.store(base + offs + 129, total, mask=h < 8)


@triton.jit
def _merge(Part, Out, SPLITS: tl.constexpr):
    head = tl.program_id(0)
    s = tl.arange(0, SPLITS)
    d = tl.arange(0, 128)
    ptr = Part + (head * SPLITS + s) * 130
    m = tl.load(ptr + 128)
    z = tl.load(ptr + 129)
    scale = tl.exp2(m - tl.max(m, 0))
    denom = tl.sum(z * scale, 0)
    val = tl.load(ptr[:, None] + d[None, :])
    result = tl.sum(val * scale[:, None], 0) / denom
    tl.store(Out + head * 128 + d, result)


def decode(q, ki, ks, vi, vs, kt, vt, pads, scale):
    """No prefix expansion. Output is contiguous [batch, 1, 32, 128]."""
    b, _, n, _ = ki.shape
    t = kt.shape[2]
    assert q.shape == (b, 32, 1, 128) and 0 < n <= 131072 and 1 <= t <= 4096
    assert ki.shape == vi.shape == (b, 4, n, 128) and ks.shape == vs.shape == (b, 4, n)
    assert kt.shape == vt.shape == (b, 4, t, 128) and pads.shape == (b,)
    assert ki.dtype == vi.dtype == torch.int8 and ks.dtype == vs.dtype == torch.float16
    assert q.dtype == kt.dtype == vt.dtype and q.dtype in (torch.bfloat16, torch.float32)
    assert pads.dtype == torch.int32 and q.stride(-1) == kt.stride(-1) == vt.stride(-1) == 1
    assert all(x.is_contiguous() for x in (ki, ks, vi, vs, pads))
    assert all(x.device == q.device for x in (ki, ks, vi, vs, kt, vt, pads))
    splits = min(128, triton.next_power_of_2(triton.cdiv(n, 64)))
    # Short prefixes should not put a whole 4K continuation on a single CTA.
    # Long prefixes (n>=8192) use the same 128-way launch for every tail length.
    if t > 32 and splits < 128:
        splits = max(splits, 128 if b == 1 else 16)
    part = torch.empty((b, 32, splits, 130), dtype=torch.float32, device=q.device)
    out = torch.empty((b, 1, 32, 128), dtype=q.dtype, device=q.device)
    _partial[(splits, b * 4)](q, ki, ks, vi, vs, kt, vt, pads, part, n, t, float(scale),
                               *q.stride()[:2], *kt.stride()[:3], *vt.stride()[:3], splits,
                               num_warps=2, num_stages=2)
    _merge[(b * 32,)](part, out, splits, num_warps=4 if splits >= 32 else 1)
    return out
