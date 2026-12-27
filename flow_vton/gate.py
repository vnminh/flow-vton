"""Gated person -> garment attention, independent of the model that uses it.

For the chosen heads, with a = softmax(q k / sqrt(d)) over all tokens and garment mass m(i) = sum of a(i, j) over garment j:
    a_gate(i, j) = m(i) * a(i, j) w(i, j) / sum_j' a(i, j') w(i, j')
    a_new(i, j)  = c(i) a_gate(i, j) + (1 - c(i)) a(i, j)
Text and person tokens keep their weight. a w renormalised equals softmax(logits + log w) over the garment tokens, so
everything is computed with memory-efficient attention and gradients reach w.
"""
import torch
import torch.nn.functional as F

SDPA = F.scaled_dot_product_attention
NEAR = 24.          # pixels at 512x384: how close counts as "the right place" when heads are chosen


def gated_attention(q, k, v, person, garment, heads, log_w, cover, rows=slice(None)):
    """q, k, v (B, H, L, d); person, garment: slices of the tokens; heads: indices; rows: batch elements that are gated."""
    out = SDPA(q, k, v)
    kind = q.device.type
    with torch.autocast(kind, enabled=False):
        q, k, v = (t[rows][:, heads].float() for t in (q, k, v))
        q, inside = q[:, :, person], torch.zeros(k.shape[2], 1, device=k.device)
        inside[garment] = 1
        own = SDPA(q, k, v * inside)                                  # what the garment tokens contribute now
        mass = SDPA(q, k, inside.expand_as(k).contiguous())[..., :1]
        near = SDPA(q, k[:, :, garment], v[:, :, garment], attn_mask=log_w[:, None].to(q.dtype))
        change = cover[:, None, :, None] * (mass * near - own)
    full = torch.zeros_like(out)
    part = full[rows]                                                  # out-of-place, so that autograd is happy
    picked = torch.zeros_like(part[:, heads]).index_copy(2, torch.arange(out.shape[2], device=out.device)[person], change.to(out.dtype))
    part = part.index_copy(1, heads, picked)
    index = torch.arange(len(out), device=out.device)[rows]
    return out + full.index_copy(0, index, part)


@torch.no_grad()
def right_share(q, k, person, garment, points, grid):
    """Per head: share of the garment attention within NEAR pixels of the matched place. points (M, 2, 2) in 0..1. One image."""
    h, w = grid
    px = points.new_tensor([384, 512])
    cell = (points[:, 0] * points.new_tensor([w, h])).long()
    i = (cell[:, 1].clamp(0, h - 1) * w + cell[:, 0].clamp(0, w - 1))
    use, back = i.unique(return_inverse=True)
    target = torch.zeros(len(use), 2, device=q.device).index_add(0, back, points[:, 1] * px) / back.bincount()[:, None]
    y, x = torch.meshgrid((torch.arange(h, device=q.device) + .5) / h, (torch.arange(w, device=q.device) + .5) / w, indexing="ij")
    near = torch.cdist(target, torch.stack([x, y], -1).view(-1, 2) * px) <= NEAR
    q = q[:, person][:, use].float()
    att = (q @ k.float().transpose(1, 2) / q.shape[-1] ** .5).softmax(-1)[..., garment]
    return ((att * near).sum(-1) / att.sum(-1).clamp_min(1e-9)).mean(1).cpu()


class Controller:
    """Decides what happens in each attention layer. mode: off, gate or probe."""

    def __init__(self, heads=None):
        self.mode, self.heads, self.regions, self.points, self.scores = "off", heads or {}, None, None, {}

    def attend(self, name, q, k, v, person, garment, grid):
        """With classifier-free guidance the batch is [without garment, with garment]: only the last part is touched."""
        count = len(self.regions.field) if self.mode == "gate" else len(self.points) if self.mode == "probe" else len(q)
        rows = slice(len(q) - count, None)
        if self.mode == "gate" and name in self.heads:
            return gated_attention(q, k, v, person, garment, self.heads[name].to(q.device), *self.regions.get(grid), rows)
        if self.mode == "probe":
            for b, pts in enumerate(self.points):
                s = right_share(q[rows][b], k[rows][b], person, garment, pts.to(q.device), grid)
                total, n = self.scores.get(name, (0, 0))
                self.scores[name] = (total + s, n + 1)
        return SDPA(q, k, v)

    def choose(self, share):
        """Heads whose garment attention is at least `share` in the right place, as {layer: head indices}."""
        self.table = {n: total / count for n, (total, count) in self.scores.items()}
        self.heads = {n: (s >= share).nonzero()[:, 0] for n, s in self.table.items() if (s >= share).any()}
        return self.heads


def grid_of(tokens):
    """4:3 token grid."""
    w = round((tokens * 3 / 4) ** .5)
    assert tokens % w == 0 and tokens // w * 3 == w * 4, f"{tokens} tokens are not a 4:3 grid"
    return tokens // w, w
