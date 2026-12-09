import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _pair(U, G, D, Y, Z, N, BACK: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    mask = i < N
    u = tl.load(U + i, mask, 0.0).to(tl.float32)
    g = tl.load(G + i, mask, 0.0).to(tl.float32)
    a = libdevice.tanh(g / 4.0)
    b = libdevice.tanh(u / 25.0)
    s = tl.sigmoid(g)
    if BACK:
        d = tl.load(D + i, mask, 0.0).to(tl.float32)
        tl.store(Y + i, d * (4.0 * a * s) * (1.0 - b * b), mask)
        tl.store(
            Z + i, d * (25.0 * b) * s * ((1.0 - a * a) + 4.0 * a * (1.0 - s)), mask
        )
    else:
        tl.store(Y + i, (4.0 * a * s) * (25.0 * b), mask)


class Pair(torch.autograd.Function):
    @staticmethod
    def forward(ctx, u, g):
        ctx.save_for_backward(u, g)
        y = torch.empty_like(u)
        _pair[(triton.cdiv(u.numel(), 512),)](u, g, u, y, y, u.numel(), False, 512)
        return y

    @staticmethod
    def backward(ctx, d):
        u, g = ctx.saved_tensors
        du, dg = torch.empty_like(u), torch.empty_like(g)
        _pair[(triton.cdiv(u.numel(), 512),)](
            u, g, d.contiguous(), du, dg, u.numel(), True, 512
        )
        return du, dg


@triton.jit
def _butterfly(
    X, Scale, Y, K: tl.constexpr, R: tl.constexpr, QUANT: tl.constexpr, B: tl.constexpr
):
    idx = tl.program_id(0) * B + tl.arange(0, B)
    v = tl.load(X + idx)
    if QUANT:
        v = (v.to(tl.float32) * tl.load(Scale + idx // K)).to(Y.dtype.element_ty)
    z = v.to(tl.float32)
    for j in tl.static_range(0, 4):
        if R >= (4 << (2 * j)):
            t = tl.reshape(z, (B // (4 << (2 * j)), 4, 1 << (2 * j)))
            z = tl.reshape(tl.sum(t, 1)[:, None, :] - 2.0 * tl.flip(t, 1), (B,))
    tl.store(Y + idx, z * (1.0 / tl.sqrt(float(R))))


def butterfly(x, r, scale=None, dtype=None):
    y = torch.empty_like(x, dtype=dtype or x.dtype)
    _butterfly[(x.numel() // 1024,)](
        x, scale if scale is not None else x, y, x.shape[-1], r, scale is not None, 1024
    )
    return y
