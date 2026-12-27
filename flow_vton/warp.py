"""Smooth person -> garment warp (global affine + cubic B-spline displacement) fitted to noisy matches."""
import torch

C = 4.0  # px at 512x384, residual scale of the robust loss


def bspline(coef, x, size):
    """coef (n+3, m+3, 2) control points over the image; x (M, 2) pixels; size (H, W)."""
    rows, cols = coef.shape[0], coef.shape[1]
    n = torch.tensor([cols - 3, rows - 3], device=x.device)
    u = (x / torch.tensor([size[1], size[0]], device=x.device)).clamp(0, 1 - 1e-6) * n
    i = u.floor().long()
    t = u - i
    w = torch.stack([(1 - t) ** 3, 3 * t ** 3 - 6 * t ** 2 + 4, -3 * t ** 3 + 3 * t ** 2 + 3 * t + 1, t ** 3], -1) / 6
    o = torch.arange(4, device=x.device)
    c = coef[(i[:, 1, None] + o)[:, :, None], (i[:, 0, None] + o)[:, None, :]]
    return torch.einsum("myxc,my,mx->mc", c, w[:, 1], w[:, 0])


def robust_affine(p, q, w, rounds=20):
    one = torch.cat([p, torch.ones_like(p[:, :1])], 1)
    r, keep = torch.ones_like(w), w
    for k in range(rounds):
        s = (keep * r).sqrt()[:, None]
        a = torch.linalg.lstsq(one * s, q * s).solution
        e = (one @ a - q).norm(dim=1)
        c = max(C * 4, float(e.median()) * (2 if k < 10 else 1.5))
        r = 1 / (1 + (e / c) ** 2) ** 2
    return a


def fit(p, q, w, size, cells=(16, 12), lam=.03, iters=300, lr=1.5):
    """p person, q garment, both (M, 2) pixels; w (M,) weights. Returns f(x) and the robust weight of each match."""
    a = robust_affine(p, q, w)
    affine = lambda x: torch.cat([x, torch.ones_like(x[:, :1])], 1) @ a
    coef = torch.zeros(cells[0] + 3, cells[1] + 3, 2, device=p.device, requires_grad=True)
    opt = torch.optim.Adam([coef], lr=lr)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters, lr * .02)
    base = affine(p)
    for it in range(iters):
        r2 = (base + bspline(coef, p, size) - q).square().sum(1)
        c2 = (C * (4 if it < iters / 3 else 1)) ** 2
        data = (r2 / (1 + r2 / c2) * w).sum() / w.sum()
        bend = sum(k * d.square().sum() for k, d in (
            (1, coef.diff(n=2, dim=0)), (1, coef.diff(n=2, dim=1)), (2, coef.diff(dim=0).diff(dim=1))))
        opt.zero_grad()
        (data + lam * bend).backward()
        opt.step()
        sch.step()
    coef = coef.detach()
    f = lambda x: affine(x) + bspline(coef, x, size)
    r2 = (f(p) - q).square().sum(1)
    return f, 1 / (1 + r2 / C ** 2) ** 2
