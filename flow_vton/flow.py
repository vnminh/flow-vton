"""From a person -> garment flow to the garment region every person patch may look at."""
import torch
import torch.nn.functional as F

from .warpnet import sample

EPS, NONE = 1e-3, float("-inf")


def flow_to_shares(coords, valid, garment_grid, person_grid):
    """A(i, j): share of the points of person patch i whose flow lands in garment patch j (bilinear, "soft" counting).

    coords (h, w, 2): garment x, y in 0..1 of a regular lattice of points on the person; valid (h, w) bool.
    Returns A (P, G) and the coverage c(i) = sum_j A(i, j). Differentiable in coords.
    """
    h, w = valid.shape
    (ph, pw), (gh, gw) = person_grid, garment_grid
    x, y = coords[..., 0], coords[..., 1]
    valid = valid & (x >= 0) & (y >= 0) & (x < 1) & (y < 1)
    rows = torch.arange(h, device=x.device)[:, None] * ph // h
    cols = torch.arange(w, device=x.device)[None] * pw // w
    person = (rows * pw + cols)[valid]
    x, y = x[valid] * gw - .5, y[valid] * gh - .5
    x0, y0 = x.detach().floor(), y.detach().floor()
    fx, fy = x - x0, y - y0
    att = torch.zeros(ph * pw * gh * gw, dtype=coords.dtype, device=x.device)
    for dx, wx in ((0, 1 - fx), (1, fx)):
        for dy, wy in ((0, 1 - fy), (1, fy)):
            j = (y0 + dy).long().clamp(0, gh - 1) * gw + (x0 + dx).long().clamp(0, gw - 1)
            att = att.index_add(0, person * gh * gw + j, wx * wy)
    att = att.view(ph * pw, gh * gw) / (h * w / (ph * pw))
    return att, att.sum(1)


def log_region(shares, garment_grid, radius=0, tau=0.):
    """log w(i, j), added to the attention logits. tau = 0: hard region (A > 0, widened by `radius` patches).
    tau > 0: soft region w = (A + eps) / (A + tau), through which the warp network can be trained."""
    if tau:
        return (shares + EPS).log() - (shares + tau).log()
    near = shares > 0
    if radius:
        near = F.max_pool2d(near.float().view(-1, 1, *garment_grid), 2 * radius + 1, 1, radius).flatten(1) > 0
    out = torch.where(near, 0., NONE)
    return out.masked_fill(~near.any(1, keepdim=True), 0.)   # no target: coverage is 0, the row is never used


class Regions:
    """The warp network's guess for a batch, turned into regions for any attention grid."""

    def __init__(self, warp, warp_in, tau=0., radius=0):
        """warp_in: (B, 11, 256, 192) uint8, see data.warp_input."""
        x = warp_in.float() / 255
        self.field, self.garment, self.hidden, self.tau, self.radius, self.cache = warp(x), x[:, 9:10], x[:, 10:11], tau, radius, {}

    def flow(self, h, w):
        """Lattice of h x w points: garment coordinates (B, h, w, 2) and validity (hidden area, lands on the garment)."""
        device, b = self.field.device, len(self.field)
        y, x = torch.meshgrid((torch.arange(h, device=device) + .5) / h, (torch.arange(w, device=device) + .5) / w, indexing="ij")
        p = torch.stack([x, y], -1).view(1, -1, 2).expand(b, -1, -1)
        c = sample(self.field.float(), p).view(b, h, w, 2)
        look = lambda im, at: F.grid_sample(im, at * 2 - 1, align_corners=False)[:, 0] > .5
        return c, look(self.hidden, p.view(b, h, w, 2)) & look(self.garment, c.detach())

    def get(self, grid):
        """log w (B, N, N) and coverage (B, N) for an attention layer whose person and garment grids are `grid`."""
        if grid not in self.cache:
            sub = 8 if grid[0] <= 64 else 4
            coords, valid = self.flow(grid[0] * sub, grid[1] * sub)
            radius = self.radius + (grid[0] > 64)            # finer layers: the same reach in pixels
            pairs = [flow_to_shares(c, v, grid, grid) for c, v in zip(coords, valid)]
            self.cache[grid] = (torch.stack([log_region(a, grid, radius, self.tau) for a, _ in pairs]), torch.stack([c for _, c in pairs]))
        return self.cache[grid]
