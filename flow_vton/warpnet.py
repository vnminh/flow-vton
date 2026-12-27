"""Small network that guesses the person -> garment warp from the try-on inputs only (no answer photo)."""
import torch
import torch.nn as nn
import torch.nn.functional as F

SIZE, GRID = (256, 192), (16, 12)


def encoder(cin, d):
    layers, c = [], cin
    for w in (32, 64, 128, d):
        layers += [nn.Conv2d(c, w, 3, 2, 1), nn.GroupNorm(8, w), nn.SiLU(), nn.Conv2d(w, w, 3, 1, 1), nn.GroupNorm(8, w), nn.SiLU()]
        c = w
    return nn.Sequential(*layers)


class WarpNet(nn.Module):
    """person: agnostic RGB + DensePose RGB; garment: RGB + mask. Output (B, 2, 16, 12): garment x, y in 0..1 at cell centres."""

    def __init__(self, d=192, depth=4):
        super().__init__()
        self.person, self.garment = encoder(6, d), encoder(4, d)
        self.pos = nn.Parameter(torch.randn(1, 2 * GRID[0] * GRID[1], d) * .02)
        layer = nn.TransformerEncoderLayer(d, 6, 4 * d, .1, "gelu", batch_first=True, norm_first=True)
        self.mix = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2))
        nn.init.zeros_(self.out[1].weight), nn.init.zeros_(self.out[1].bias)
        y, x = torch.meshgrid((torch.arange(GRID[0]) + .5) / GRID[0], (torch.arange(GRID[1]) + .5) / GRID[1], indexing="ij")
        self.register_buffer("base", torch.stack([x, y])[None])

    def forward(self, person, garment):
        t = torch.cat([self.person(person).flatten(2), self.garment(garment).flatten(2)], 2).transpose(1, 2)
        t = self.mix(t + self.pos)[:, :GRID[0] * GRID[1]]
        return self.base + self.out(t).transpose(1, 2).unflatten(2, GRID)


def sample(field, p):
    """Warp at points p (B, M, 2) in 0..1. Linear extrapolation outside the outer cell centres."""
    f = torch.cat([2 * field[:, :, :1] - field[:, :, 1:2], field, 2 * field[:, :, -1:] - field[:, :, -2:-1]], 2)
    f = torch.cat([2 * f[..., :1] - f[..., 1:2], f, 2 * f[..., -1:] - f[..., -2:-1]], 3)
    n = p.new_tensor([GRID[1], GRID[0]])
    g = (p * n + 1) / (n + 2) * 2 - 1
    return F.grid_sample(f, g[:, None], align_corners=False, padding_mode="border")[:, :, 0].transpose(1, 2)


def bend(f):
    return f.diff(n=2, dim=2).square().mean() + f.diff(n=2, dim=3).square().mean() + 2 * f.diff(dim=2).diff(dim=3).square().mean()
