"""Small random models on the CPU: the gate must equal a brute-force computation, checkpoints must rebuild the same model."""
import pathlib
import sys

import pytest
import torch
import torch.nn.functional as F
from diffusers import Flux2Transformer2DModel, UNet2DConditionModel

sys.path[:0] = [str(pathlib.Path(__file__).resolve().parents[1] / d) for d in ("", "steps")]
from flow_vton import flow, gate
from flow_vton.flux import TEXT, FluxTryOn, drop_garment
from flow_vton.warpnet import WarpNet, match_loss

SIZE, GRID, N = (128, 96), (8, 6), 48
TINY = dict(in_channels=128, num_layers=1, num_single_layers=3, attention_head_dim=32, num_attention_heads=4, joint_attention_dim=64,
            axes_dims_rope=(8, 8, 8, 8), guidance_embeds=False, rope_theta=2000)


def net():
    torch.manual_seed(0)
    return Flux2Transformer2DModel(**TINY)


def inputs(b=2):
    g = torch.Generator().manual_seed(1)
    return torch.randn(b, N, 128, generator=g), torch.randn(b, 3, N, 128, generator=g), torch.linspace(.3, .7, b), torch.randn(1, TEXT, 64, generator=g)


def regions(b=2, tau=0., radius=0):
    torch.manual_seed(2)
    warp = WarpNet().eval()
    torch.nn.init.normal_(warp.out[1].weight, std=.02)
    x = torch.randint(0, 255, (b, 11, 256, 192), dtype=torch.uint8)
    x[:, 9:] = 255
    x[:, 10, :60] = 0                       # part of the person is not painted
    return flow.Regions(warp, x, tau, radius), warp


def test_shares_are_pixel_fractions():
    y, x = torch.meshgrid((torch.arange(128) + .5) / 128, (torch.arange(96) + .5) / 96, indexing="ij")
    same = torch.stack([x, y], -1).double()
    a, c = flow.flow_to_shares(same, torch.ones(128, 96, dtype=torch.bool), GRID, GRID)
    assert torch.allclose(c, torch.ones(N).double()) and (a.argmax(1) == torch.arange(N)).all()
    shift = same + torch.tensor([1 / 6, 0]).double()          # one patch to the right: the last column falls off
    a, c = flow.flow_to_shares(shift, torch.ones(128, 96, dtype=torch.bool), GRID, GRID)
    assert c.view(GRID)[:, -1].max() == 0 and (a.view(*GRID, N)[:, :-1].argmax(-1) == torch.arange(N).view(GRID)[:, 1:]).all()


@pytest.mark.parametrize("tau,radius", [(0., 0), (0., 1), (.05, 0)])
def test_gate_equals_brute_force(tau, radius):
    g = torch.Generator().manual_seed(3)
    q, k, v = (torch.randn(2, 4, 10 + 2 * N, 16, generator=g) for _ in range(3))
    person, garment, heads = slice(10, 10 + N), slice(10 + N, None), torch.tensor([1, 3])
    log_w, c = regions(1, tau, radius)[0].get(GRID)
    out = gate.gated_attention(q, k, v, person, garment, heads, log_w, c, rows=slice(1, None))
    att = (q @ k.transpose(-1, -2) / 4).softmax(-1)
    for h in heads:
        own = att[1, h, person][:, garment]
        kept = own * log_w[0].exp()
        new = own.sum(1, keepdim=True) * kept / kept.sum(1, keepdim=True).clamp_min(1e-12)
        att[1, h, 10:10 + N, 10 + N:] = c[0][:, None] * new + (1 - c[0][:, None]) * own
    assert 0 < c.min() + c.max() and torch.allclose(out, att @ v, atol=1e-4)
    assert torch.allclose(att.sum(-1), torch.ones(2, 4, 10 + 2 * N), atol=1e-4)


def test_flux_gate_only_changes_the_guided_half():
    m, (x, cond, t, text) = FluxTryOn(net(), SIZE), inputs()
    base = m(x, cond, t, text)
    c = gate.Controller({"double.0": torch.tensor([0, 2]), "single.1": torch.tensor([1])})
    c.mode, c.regions = "gate", regions(1)[0]
    m.set_control(c)
    new = m(x, cond, t, text)
    assert torch.allclose(new[0], base[0], atol=1e-5) and (new[1] - base[1]).abs().max() > 1e-4
    m.set_control(None)
    assert torch.equal(m(x, cond, t, text), base)
    assert m.generate(cond, text, [0, 1], 2, cfg=2.).shape == x.shape


def test_checkpoint_rebuilds_the_model(tmp_path):
    args = inputs()
    g = torch.Generator().manual_seed(4)
    lora, tr = {}, net()
    for name in ("transformer_blocks.0.attn.to_q", "single_transformer_blocks.1.attn.to_qkv_mlp_proj", "single_transformer_blocks.1.attn.to_out"):
        w = tr.get_submodule(name).weight
        lora[f"{name}.lora_A.default.weight"] = torch.randn(4, w.shape[1], generator=g) * .1
        lora[f"{name}.lora_B.default.weight"] = torch.randn(w.shape[0], 4, generator=g) * .1
    torch.save({"lora": lora}, tmp_path / "r0.pt")
    m = FluxTryOn(tr, SIZE, tmp_path / "r0.pt", train=True)
    assert (m(*args) - FluxTryOn(net(), SIZE)(*args)).abs().max() > 1e-3
    with torch.no_grad():
        for p in m.trainable().values():
            p.add_(torch.randn(p.shape, generator=g).to(torch.bfloat16).float() * .01)
            p.copy_(p.to(torch.bfloat16))
    torch.save(m.checkpoint(m.trainable()), tmp_path / "b1.pt")
    again = FluxTryOn(net(), SIZE, tmp_path / "b1.pt")
    assert torch.allclose(again(*args), m(*args), atol=1e-4)


def test_joint_training_reaches_attention_and_warp_only():
    m, (x, cond, t, text) = FluxTryOn(net(), SIZE, train=True), inputs()
    c = gate.Controller({"single.0": torch.tensor([0, 1, 2, 3]), "double.0": torch.tensor([1])})
    c.mode = "gate"
    c.regions, warp = regions(2, tau=.05)
    m.set_control(c)
    m.train()
    m(x, drop_garment(cond, torch.tensor([True, False])), t, text).square().mean().backward()
    mine = {id(p) for p in m.trainable().values()}
    assert all((p.grad is not None and p.grad.abs().sum() > 0) for n, p in m.trainable().items() if "added" not in n and "add" not in n)
    assert all(p.grad is None for p in m.parameters() if id(p) not in mine)
    grads = [p.grad for p in warp.parameters()]
    assert all(torch.isfinite(p).all() for p in grads if p is not None) and warp.out[1].weight.grad.abs().sum() > 0


def test_probe_finds_the_head_that_follows_the_match():
    p = torch.rand(60, 2, generator=torch.Generator().manual_seed(5))
    i = (p[:, 1] * 8).long() * 6 + (p[:, 0] * 6).long()
    eye = torch.eye(N)
    q, k = torch.zeros(2, 2 * N, N), torch.zeros(2, 2 * N, N)
    q[0, i], k[:, N:] = 80 * eye[i], eye          # head 0 looks at the same place, head 1 everywhere
    centre = torch.stack([(i % 6 + .5) / 6, (i // 6 + .5) / 8], 1)
    s = gate.right_share(q, k, slice(0, N), slice(N, None), torch.stack([p, centre], 1), GRID)
    assert s[0] > .9 and s[1] < .1


def test_unet_hook_leaves_the_model_unchanged_when_off():
    pytest.importorskip("cv2")
    from baselines import hook
    torch.manual_seed(0)
    unet = UNet2DConditionModel(sample_size=16, block_out_channels=(32, 64), layers_per_block=1, down_block_types=("CrossAttnDownBlock2D", "DownBlock2D"),
                                up_block_types=("UpBlock2D", "CrossAttnUpBlock2D"), cross_attention_dim=32, attention_head_dim=4).eval()
    x, text = torch.randn(2, 4, 32, 12), torch.randn(2, 5, 32)      # person above garment, 16x12 each
    base = unet(x, 5, text).sample
    c = gate.Controller()
    hook(unet, c)
    assert torch.allclose(unet(x, 5, text).sample, base, atol=1e-5)
    c.mode, c.points = "probe", [torch.rand(50, 2, 2)]
    unet(x, 5, text)
    assert c.choose(0.) and set(c.heads) == set(n for n in unet.attn_processors if "attn1" in n)
    c.mode, c.regions = "gate", regions(1)[0]
    new = unet(x, 5, text).sample
    assert torch.allclose(new[0], base[0], atol=1e-4) and (new[1] - base[1]).abs().max() > 1e-4
    assert F.scaled_dot_product_attention is gate.SDPA


def test_match_loss_prefers_the_right_flow():
    f = WarpNet().base
    p = torch.rand(1, 50, 2)
    assert match_loss(f, torch.stack([p, p], 1)) < match_loss(f, torch.stack([p, p + .1], 1))


def test_radius_choice_needs_a_clear_gain():
    import numpy as np
    from choose_radius import judge
    r = np.random.default_rng(0)
    base, printed = r.uniform(.2, .4, 100), np.arange(100) < 30
    noise = lambda size: r.normal(0, size, 100)
    better = np.where(printed, -.02, 0) + noise(.01)
    assert judge({"idm": base, "r0": base + .01 + noise(.01), "r1": base + better}, printed, "idm")[1:] == (0, "r1")
    assert judge({"idm": base, "r0": base + .01 + noise(.01)}, printed, "idm")[1] == 4
    wide = noise(.05)
    assert judge({"idm": base, "r0": base - .005 + wide - wide.mean()}, printed & False, "idm")[1] == 3


def test_gate_fits_the_attention_of_a_unet():
    """The hook of steps/baselines.py on [person | garment] tokens: only the guided half and the person tokens change."""
    from baselines import Hooked
    from diffusers.models.attention_processor import Attention, AttnProcessor2_0
    torch.manual_seed(0)
    att, x = Attention(32, heads=2, dim_head=16), torch.randn(2, 2 * N, 32)
    base = att(x)
    c = gate.Controller({"a.attn1.processor": torch.tensor([1])})
    c.mode, c.regions = "gate", regions(1)[0]
    att.set_processor(Hooked("a.attn1.processor", AttnProcessor2_0(), c))
    new = att(x)
    assert torch.allclose(new[0], base[0], atol=1e-5) and torch.allclose(new[1, N:], base[1, N:], atol=1e-5)
    assert (new[1, :N] - base[1, :N]).abs().max() > 1e-4 and F.scaled_dot_product_attention is gate.SDPA
