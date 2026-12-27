"""Turn a pixel-level person -> garment flow into patch-level attention."""
import torch


def flow_to_attention(coords, valid, garment_size, patch=16, soft=True):
    """Share of each person patch's pixels that land in each garment patch.

    coords: (H, W, 2) x, y on the garment image in pixels, pixel centres at integer + 0.5.
    valid:  (H, W) bool, False where the pixel has no counterpart.
    Returns attention (person patches, garment patches) and confidence (person patches,).
    """
    h, w = valid.shape
    gh, gw = garment_size[0] // patch, garment_size[1] // patch
    x, y = coords[..., 0], coords[..., 1]
    valid = valid & (x >= 0) & (y >= 0) & (x < garment_size[1]) & (y < garment_size[0])
    rows = torch.arange(h, device=x.device)[:, None] // patch
    cols = torch.arange(w, device=x.device)[None] // patch
    person = (rows * (w // patch) + cols)[valid]
    x, y = x[valid] / patch, y[valid] / patch
    att = torch.zeros((h // patch) * (w // patch), gh * gw, dtype=coords.dtype, device=x.device)

    def add(cx, cy, weight):
        cx, cy = cx.long().clamp(0, gw - 1), cy.long().clamp(0, gh - 1)
        return att.index_put((person, cy * gw + cx), weight, accumulate=True)

    if soft:
        x, y = x - .5, y - .5
        x0, y0 = x.detach().floor(), y.detach().floor()
        fx, fy = x - x0, y - y0
        for dx, wx in ((0, 1 - fx), (1, fx)):
            for dy, wy in ((0, 1 - fy), (1, fy)):
                att = add(x0 + dx, y0 + dy, wx * wy)
    else:
        att = add(x.floor(), y.floor(), torch.ones_like(x))
    att = att / patch ** 2
    return att, att.sum(1)


def replace_garment_block(attn, flow_attn, conf, garment, alpha=1.0):
    """attn: (..., person patches, all tokens) after softmax; garment: slice of the garment tokens."""
    own = attn[..., garment]
    mass = own.sum(-1, keepdim=True)
    out = attn.clone()
    out[..., garment] = mass * alpha * flow_attn + (1 - alpha * conf)[:, None] * own
    return out
