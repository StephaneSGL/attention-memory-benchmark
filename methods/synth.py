"""R040 grid checks and PyTorch latency measurements on synthetic streams."""
import statistics
import time

import torch

N = 422
D = 4


def _step(state, t, k, v, q):
    # The caller supplies t. The device holds 24 FP32 scalars.
    keys, values, cross = state
    keys.add_(k)
    values.add_(v)
    cross.addr_(k, v)
    s = q @ keys
    a = ((47 - 14 * s / t) / 38).clamp_min(97 / 64)
    return (q @ cross + a * values) / (s + t * a)


def _state(x):
    return x.new_zeros(D), x.new_zeros(D), x.new_zeros(D, D)


def _stream(name, device):
    # Boundary case in units of 1/16.
    rows = []
    for i in range(N):
        j = i % 85
        x, y, z = (-19, -5, 5) if j < 53 else ((-8, -4, -11) if j < 84 else (19, 5, 99))
        rows.append([[x, y, 0, 0], [z, 0, 0, 0], [19, 5, 0, 0]])
    base = torch.tensor(rows, device=device, dtype=torch.float32) / 16
    state = _state(base)
    last = base.new_zeros(D)
    inputs, outputs = [], []
    for i, row in enumerate(base):
        k, v, q = row.unbind()
        if name.startswith("feedback"):
            # The input depends on the previous R040 response.
            sign = 2 * (last.roll(1) >= 0).float() - 1
            q = q.roll(i % D) * sign
            k = k.roll(i % D) * sign
            v = v.roll(i % D) * sign
            if name == "feedback_b":
                q = -q
                v = -v.roll(1)
        elif name == "zero":
            v = torch.zeros_like(v)
        last = _step(state, i + 1, k, v, q)
        inputs.append(torch.stack((k, v, q)))
        outputs.append(last)
    return torch.stack(inputs), torch.stack(outputs)


def _check(x, y):
    k, v, q = x.double().unbind(1)
    if not ((x * 16).eq((x * 16).round()).all() and v.abs().max() <= 16
            and k.square().sum(-1).max() <= 386 / 256
            and q.square().sum(-1).max() <= 386 / 256):
        raise ValueError("Invalid R040 grid")
    # Independent FP64 oracle on exactly the same adaptive stream.
    ratios = []
    for t, query in enumerate(q, 1):
        p = (k[:t] @ query).softmax(0)
        err = (y[t - 1].double() - p @ v[:t]).norm()
        tol = N ** (-1 / 8) * p.norm() * v[:t].norm()
        ratios.append(err / tol.clamp_min(1e-100))
    ratio = torch.stack(ratios)
    if not torch.isfinite(ratio).all() or ratio.max() > 1:
        raise ArithmeticError("R040 tolerance exceeded")
    return {"max_ratio": round(ratio.max().item(), 9), "prefix": int(ratio.argmax()) + 1}


def _measure(x):
    # One insertion and one read per prefix. Inputs already on device.
    rows = [row.unbind() for row in x]
    cache_k, cache_v = x.new_empty(N, D), x.new_empty(N, D)
    state = _state(x)

    def direct():
        for i, (k, v, q) in enumerate(rows):
            cache_k[i].copy_(k)
            cache_v[i].copy_(v)
            out = (cache_k[:i + 1] @ q).softmax(0) @ cache_v[:i + 1]
        return out

    def affine():
        for a in state:
            a.zero_()
        for t, (k, v, q) in enumerate(rows, 1):
            out = _step(state, t, k, v, q)
        return out

    def sync():
        if x.is_cuda:
            torch.cuda.synchronize(x.device)

    methods = (("r040", affine), ("softmax", direct))
    times = {key: [] for key, _ in methods}
    for _, fn in methods:
        fn()
    sync()
    for r in range(4):
        for key, fn in methods[::(-1 if r % 2 else 1)]:
            start = time.perf_counter()
            fn()
            sync()
            times[key].append(round((time.perf_counter() - start) * 1e6 / N, 4))
    return {"replay": "feedback_a", "warmup": 1, "reps": 4,
            "wall_us_per_step": times,
            "median_us_per_step": {k: round(statistics.median(v), 4) for k, v in times.items()}}


@torch.inference_mode()
def run(device):
    report = {"device": str(device), "n": N, "d": D, "fraction_bits": 4,
              "compute": "FP32 eager", "oracle": "FP64", "cases": {}}
    for name in ("boundary", "feedback_a", "feedback_b", "zero"):
        x, y = _stream(name, device)
        report["cases"][name] = _check(x, y)
        if name == "zero" and y.count_nonzero():
            raise ArithmeticError("Nonzero output for zero values")
        if name == "boundary" and abs(report["cases"][name]["max_ratio"] - 0.997734) > 1e-4:
            raise ArithmeticError("R040 boundary case mismatch")
        if name == "feedback_a":
            replay = x
    report["timing"] = _measure(replay)
    return report
