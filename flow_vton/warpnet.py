"""Small network that guesses the person -> garment flow from the try-on inputs only (never the answer photo)."""
import torch
import torch.nn as nn
import torch.nn.functional as F

GRID = (16, 12)


def encoder(cin, d):
    layers, c = [], cin
    for w in (32, 64, 128, d):
        layers += [nn.Conv2d(c, w, 3, 2, 1), nn.GroupNorm(8, w), nn.SiLU(), nn.Conv2d(w, w, 3, 1, 1), nn.GroupNorm(8, w), nn.SiLU()]
        c = w
    return nn.Sequential(*layers)


class WarpNet(nn.Module):
    """Input: data.warp_input / 255, (B, 11, 256, 192). Output (B, 2, 16, 12): garment x, y in 0..1 at the cell centres."""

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

    def forward(self, x):
        t = torch.cat([self.person(x[:, :6]).flatten(2), self.garment(x[:, 6:10]).flatten(2)], 2).transpose(1, 2)
        t = self.mix(t + self.pos)[:, :GRID[0] * GRID[1]]
        return self.base + self.out(t).transpose(1, 2).unflatten(2, GRID)


def sample(field, p):
    """Flow at points p (B, M, 2) in 0..1. Linear extrapolation outside the outer cell centres."""
    f = torch.cat([2 * field[:, :, :1] - field[:, :, 1:2], field, 2 * field[:, :, -1:] - field[:, :, -2:-1]], 2)
    f = torch.cat([2 * f[..., :1] - f[..., 1:2], f, 2 * f[..., -1:] - f[..., -2:-1]], 3)
    n = p.new_tensor([GRID[1], GRID[0]])
    g = (p * n + 1) / (n + 2) * 2 - 1
    return F.grid_sample(f, g[:, None], align_corners=False, padding_mode="border")[:, :, 0].transpose(1, 2)


def bend(f):
    return f.diff(n=2, dim=2).square().mean() + f.diff(n=2, dim=3).square().mean() + 2 * f.diff(dim=2).diff(dim=3).square().mean()


def match_error(field, pq):
    """Distance between predicted and matched garment points, in pixels at 512x384. pq (B, 2, M, 2)."""
    return ((sample(field, pq[:, 0]) - pq[:, 1]) * pq.new_tensor([384, 512])).norm(dim=2)


def match_loss(field, pq):
    """Robust distance (far-off matches count less) plus a bending penalty."""
    e = match_error(field, pq)
    return (e / (1 + e / 32)).mean() / 16 + 3 * bend(field)


def load_warp(path, device="cuda"):
    """Accepts a warp-network file or a joint checkpoint of step B4."""
    s = torch.load(path, map_location="cpu", weights_only=True)
    s = s.get("warp", s)
    if not s or "pos" not in s:
        raise ValueError(f"{path} holds no warp network")
    net = WarpNet()
    net.load_state_dict(s)
    return net.to(device).eval()
