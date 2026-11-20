"""Faithful LittleBit layers (Lee et al., NeurIPS 2025, arXiv 2506.13771), as described in the paper's method section.

Per weight matrix W (d_out x d_in):
  primary path   W_pri = diag(h) sign(U) diag(l) sign(V)^T diag(g)      U: d_out x r_p, V: d_in x r_p
  residual path  W_res = same structure, its own U, V, h, g, l           rank r_r, models W - W_pri,0
  W_hat = W_pri + W_res; the total rank budget r = r_p + r_r is split between the two paths.
Initialisation (Dual-SVID): truncated SVD W ~ U'V'^T; signs of U', V' start the binary factors; rank-1 approximations
of |U'| and |V'| give (h, l_u) and (g, l_v); l = l_u * l_v. The residual path is Dual-SVID of W - W_pri,0.
Gradient: SmoothSign, i.e. forward sign(x), backward d/dx tanh(k x) with k = 100.
Training (done by the caller): QAT from the full-precision model by distillation, L = KL(teacher || student on outputs)
+ lambda * MSE(intermediate hidden states), lambda = 10, Adam (no weight decay), cosine decay with 2% warm-up.

Not included (other papers): LittleBit-2's internal latent rotation / Joint-ITQ; NanoQuant's ADMM initialisation,
Hessian weighting and block reconstruction.
"""
import math

import torch
import torch.nn as nn
import torch.nn.utils.parametrize as P


class SmoothSign(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, k):
        ctx.save_for_backward(x)
        ctx.k = k
        return torch.where(x >= 0, 1.0, -1.0).to(x.dtype)

    @staticmethod
    def backward(ctx, g):
        (x,) = ctx.saved_tensors
        t = torch.tanh(ctx.k * x)
        return g * ctx.k * (1 - t * t), None


def dual_svid(W, r):
    """Returns U', V' (signs are taken from these), h, g, l."""
    u, s, vh = torch.linalg.svd(W.float(), full_matrices=False)
    A = u[:, :r] * s[:r].sqrt()
    B = vh[:r].T * s[:r].sqrt()

    def rank1(M):
        a, b, c = torch.linalg.svd(M.abs(), full_matrices=False)
        x, y = a[:, 0] * b[0].sqrt(), c[0] * b[0].sqrt()
        if x.sum() < 0:                       # a rank-1 fit of a non-negative matrix can come out with both signs flipped
            x, y = -x, -y
        return x, y

    h, lu = rank1(A)
    g, lv = rank1(B)
    return A, B, h, g, lu * lv


class Path(nn.Module):
    def __init__(self, out_f, in_f, r):
        super().__init__()
        self.U = nn.Parameter(torch.randn(out_f, r) * 0.02)
        self.V = nn.Parameter(torch.randn(in_f, r) * 0.02)
        self.h = nn.Parameter(torch.ones(out_f))
        self.g = nn.Parameter(torch.ones(in_f))
        self.l = nn.Parameter(torch.full((r,), 1.0 / math.sqrt(max(1, r) * in_f)))

    def weight(self, k, continuous=False):
        sU = self.U if continuous else SmoothSign.apply(self.U, k)
        sV = self.V if continuous else SmoothSign.apply(self.V, k)
        return (self.h[:, None] * sU * self.l) @ (self.g[:, None] * sV).T

    @torch.no_grad()
    def init_from(self, W):
        A, B, h, g, l = dual_svid(W, self.U.shape[1])
        self.U.copy_(A); self.V.copy_(B); self.h.copy_(h); self.g.copy_(g); self.l.copy_(l)


class LittleBitWeight(nn.Module):
    """Parametrization: returns W_hat; the original weight is ignored once initialised."""
    k = 100.0

    def __init__(self, out_f, in_f, rank, continuous=False):
        super().__init__()
        r_p = max(1, (rank + 1) // 2)
        r_r = rank - r_p
        self.pri = Path(out_f, in_f, r_p)
        self.res = Path(out_f, in_f, r_r) if r_r > 0 else None
        self.continuous = continuous

    def forward(self, w):
        W = self.pri.weight(self.k, self.continuous)
        if self.res is not None:
            W = W + self.res.weight(self.k, self.continuous)
        return W.to(w.dtype)

    @torch.no_grad()
    def init_from(self, W):
        W = W.float().to(self.pri.U.device)             # everything on the parametrization's own device
        self.pri.init_from(W)
        if self.res is not None:
            self.res.init_from(W - self.pri.weight(self.k).float())

    def counts(self):
        paths = [self.pri] + ([self.res] if self.res is not None else [])
        binary = sum(p.U.numel() + p.V.numel() for p in paths)
        scales = sum(p.h.numel() + p.g.numel() + p.l.numel() for p in paths)
        return binary, scales


def attach(model, targets, rank, init=True, continuous=False):
    """targets: list of (module, attribute name) pairs, e.g. (block.qkv, "weight"). Replaces each weight by a
    LittleBit parametrization initialised (Dual-SVID) from the module's current weight."""
    for mod, name in targets:
        W = getattr(mod, name).detach().clone()
        p = LittleBitWeight(W.shape[0], W.shape[1], rank, continuous).to(W.device)
        if init:
            p.init_from(W)
        P.register_parametrization(mod, name, p, unsafe=True)
    return model


def budget(model):
    """(binary weights, scale entries, dense weights replaced). BPW as in the paper counts FP16 scales:
    bpw = (binary + 16 * scales) / dense."""
    binary = scales = dense = 0
    for mod in model.modules():
        for name, pl in getattr(mod, "parametrizations", {}).items():
            for f in pl:
                if isinstance(f, LittleBitWeight):
                    b, s = f.counts()
                    binary += b
                    scales += s
                    dense += pl.original.numel()
    return binary, scales, dense


def freeze_originals(model):
    """The ignored original weights must not be trained (or decayed)."""
    for mod in model.modules():
        for name, pl in getattr(mod, "parametrizations", {}).items():
            if any(isinstance(f, LittleBitWeight) for f in pl):
                pl.original.requires_grad_(False)
