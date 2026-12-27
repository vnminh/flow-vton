"""Tiny random FLUX: the replacement must equal a brute-force dense attention, and strength 0 the stock model."""
import pathlib
import sys

import torch
from diffusers import Flux2Transformer2DModel
from diffusers.models.transformers import transformer_flux2

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from flow_vton.attention import flow_to_attention, replace_garment_block
from flow_vton.model import TEXT_LEN, Control, TryOn

TINY = dict(in_channels=128, num_layers=1, num_single_layers=3, attention_head_dim=32, num_attention_heads=4,
            joint_attention_dim=64, axes_dims_rope=(8, 8, 8, 8), guidance_embeds=False, rope_theta=2000)
GRID, N = (6, 4), 24
STOCK = transformer_flux2.dispatch_attention_fn


def setup(**kw):
    torch.manual_seed(0)
    tr = Flux2Transformer2DModel(**TINY)
    g = torch.Generator().manual_seed(1)
    r = lambda *s: torch.randn(*s, generator=g).cuda()
    m = TryOn(tr, GRID, **kw)
    m.amp = False  # float32, so that rounding does not hide errors
    return m, (r(2, N, 128), r(2, 3, N, 128), torch.tensor([.3, .7]).cuda(), r(1, TEXT_LEN, 64))


def control(strength):
    y, x = torch.meshgrid(torch.arange(96) + .5, torch.arange(64) + .5, indexing="ij")
    valid = torch.ones(96, 64, dtype=torch.bool)
    valid[:20, :20] = False
    a, c = flow_to_attention(torch.stack([x, y], -1) * .7 + 9, valid, (96, 64))
    return Control(a.expand(2, -1, -1).cuda(), c.expand(2, -1).cuda(), strength[..., None].repeat(1, 1, 4).cuda(), ["flow"] * 2)


def test_zero_strength_is_stock_model():
    m, args = setup()
    m.control = control(torch.zeros(2, 4))
    ours = m(*args)
    transformer_flux2.dispatch_attention_fn = STOCK
    assert torch.allclose(ours, m(*args), atol=1e-5)


def test_replacement_equals_dense_and_is_per_element():
    m, args = setup()
    strength = torch.tensor([[1., .5, 0., 1.], [0., 0., 0., 0.]])
    base = m(*args)
    m.control = ctl = control(strength)
    ctl.strength[0, 1, 2] = 0  # heads can be left out one by one
    ours = m(*args)
    assert torch.allclose(ours[1], base[1], atol=1e-5)
    assert (ours[0] - base[0]).abs().max() > 1e-3

    def dense(q, k, v, **kw):
        q, k, v = (t.transpose(1, 2).float() for t in (q, k, v))
        a = (q @ k.transpose(-1, -2) / q.shape[-1] ** .5).softmax(-1)
        p = slice(TEXT_LEN, TEXT_LEN + N)
        for b in range(2):
            for h in range(4):
                a[b, h, p] = replace_garment_block(a[b, h, p], ctl.attention[b], ctl.confidence[b], slice(-N, None),
                                                   ctl.strength[b, m._block, h].item())
        return (a @ v).transpose(1, 2)
    transformer_flux2.dispatch_attention_fn = dense
    assert torch.allclose(ours, m(*args), atol=1e-5)


def test_resident_blocks_change_nothing():
    m, args = setup()
    a = m(*args)
    m, args = setup(resident=2)
    assert torch.allclose(a, m(*args), atol=1e-5)


def test_gate_radius_and_steps():
    """A gate as wide as the garment changes nothing; outside the step range the control is off."""
    m, args = setup()
    base = m(*args)
    m._step = 3

    def run(radius, steps):
        m.control = Control(torch.eye(N).expand(2, -1, -1).cuda(), torch.ones(2, N).cuda(), torch.ones(2, 4, 4), ["gate"] * 2,
                            [radius] * 2, [steps] * 2)
        return (m(*args) - base).abs().max().item()
    assert run(6, (0, 9)) < 1e-5
    assert run(0, (0, 9)) > 1e-4
    assert run(0, (4, 9)) == 0
