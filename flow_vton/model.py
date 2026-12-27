"""FLUX.2 klein + the R0 LoRA on a small GPU: blocks are streamed from disk/RAM, garment attention can be replaced.

Sequence in every attention layer: [text | noisy person | agnostic | densepose | garment], as in Jepa-VTON.
"""
import glob
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import AutoencoderKLFlux2, Flux2Transformer2DModel
from diffusers.models.transformers import transformer_flux2
from diffusers.pipelines.flux2.pipeline_flux2_klein import Flux2KleinPipeline, compute_empirical_mu
from safetensors import safe_open

TEXT_LEN = 64


@dataclass
class Control:
    """What replaces the person -> garment attention of each batch element.

    attention (B, N, N), confidence (B, N), strength (B, blocks, heads): 0 leaves the model untouched.
    """
    attention: torch.Tensor
    confidence: torch.Tensor
    strength: torch.Tensor
    mode: list  # per element: flow, self, gate or local
    radius: list = None  # gate: patches kept around the flow target, per element (default 1)
    steps: list = None  # denoising steps (first, last) in which each element is controlled (default all)


def _scatter_heads(x, on):
    full = x.new_zeros(len(on), *x.shape[1:])
    full[on] = x
    return full.transpose(0, 1)


class LoRALinear(nn.Module):
    def __init__(self, base, a, b):
        super().__init__()
        self.base = base
        self.register_buffer("a", a)
        self.register_buffer("b", b)

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(x, self.a.to(x.dtype)), self.b.to(x.dtype))


class TryOn(nn.Module):
    def __init__(self, transformer, grid, lora=None, device="cuda", resident=0):
        """resident: number of blocks that stay on the GPU."""
        super().__init__()
        self.tr, self.grid, self.n, self.device = transformer.eval().requires_grad_(False), grid, grid[0] * grid[1], device
        self.blocks = [*transformer.transformer_blocks, *transformer.single_transformer_blocks]
        self.control, self.probe, self._block, self._step, self.amp = None, None, None, 0, True
        for name, module in transformer.named_children():
            if name not in ("transformer_blocks", "single_transformer_blocks"):
                module.to(device)
        if lora:
            self._add_lora(lora)
        for i, block in enumerate(self.blocks):
            if i < resident:
                block.to(device)
                block.register_forward_pre_hook(lambda m, a, i=i: setattr(self, "_block", i))
            else:
                self._stream(i, block)
        h, w = grid
        image = lambda t: torch.cartesian_prod(torch.tensor([t]), torch.arange(h), torch.arange(w), torch.arange(1))
        zero = torch.arange(1)
        self.img_ids = torch.cat([image(10 * i) for i in range(4)]).to(device)
        self.txt_ids = torch.cartesian_prod(zero, zero, zero, torch.arange(TEXT_LEN)).to(device)
        transformer_flux2.dispatch_attention_fn = self._attention

    def _add_lora(self, state):
        used = 0
        for key in [k for k in state if ".lora_A." in k]:
            path = key.split(".lora_A.")[0]
            parent = self.tr.get_submodule(path.rsplit(".", 1)[0])
            leaf = path.rsplit(".", 1)[1]
            layer = LoRALinear(getattr(parent, leaf), state[key].to(self.device),
                               state[key.replace("lora_A", "lora_B")].to(self.device))
            if isinstance(parent, (nn.ModuleList, nn.Sequential)):
                parent[int(leaf)] = layer
            else:
                setattr(parent, leaf, layer)
            used += 2
        if used != len(state):
            raise ValueError("unused LoRA weights")

    def _stream(self, i, block):
        params = [(p, p.data) for p in block.parameters()]

        def load(module, args):
            self._block = i
            for p, cpu in params:
                p.data = cpu.to(self.device, non_blocking=True)

        def drop(module, args, out):
            for p, cpu in params:
                p.data = cpu
        block.register_forward_pre_hook(load)
        block.register_forward_hook(drop)

    def _attention(self, query, key, value, attn_mask=None, **kw):
        """query, key, value: (B, tokens, heads, d)."""
        out = F.scaled_dot_product_attention(*(t.transpose(1, 2) for t in (query, key, value))).transpose(1, 2)
        ctl, person = self.control, slice(TEXT_LEN, TEXT_LEN + self.n)
        on = ctl is not None and bool((ctl.strength[:, self._block] != 0).any())
        if not on and self.probe is None:
            return out
        for b in range(len(out)):
            alpha = ctl.strength[b, self._block].to(out.device) if ctl is not None else torch.zeros(query.shape[2])
            if ctl is not None and ctl.steps and not ctl.steps[b][0] <= self._step <= ctl.steps[b][1]:
                alpha = alpha * 0
            if not alpha.any() and self.probe is None:
                continue
            on, mode = alpha != 0, ctl.mode[b] if ctl is not None else None
            q, k = (t[b].transpose(0, 1).float() for t in (query, key))
            if self.probe is None:  # only the controlled heads are needed
                q, k = q[on], k[on]
            att = torch.cat([(q[h:h + 6, person] @ k[h:h + 6].transpose(1, 2) / q.shape[-1] ** .5).softmax(-1)[..., -self.n:]
                             for h in range(0, len(q), 6)])  # a few heads at a time to bound memory
            if self.probe is not None:
                self.probe(b, self._block, att)
            if not alpha.any():
                continue
            own, conf = att if self.probe is None else att[on], ctl.confidence[b].float()[:, None]
            mass = own.sum(-1, keepdim=True)
            if mode == "flow":      # every head gets the same shares
                change = mass * ctl.attention[b].float() - conf * own
            elif mode == "self":    # control without any flow: every head gets the average head of this block
                mean = own.sum(0)
                change = conf * (mass * mean / mean.sum(-1, keepdim=True) - own)
            elif mode == "gate":    # each head keeps its own pattern, but only near the place given by the flow
                r = ctl.radius[b] if ctl.radius else 1
                near = F.max_pool2d(ctl.attention[b].float().view(-1, 1, *self.grid), 2 * r + 1, 1, r).flatten(1) > 0
                kept = own * near
                change = conf * (mass * kept / kept.sum(-1, keepdim=True).clamp_min(1e-9) - own) * (kept.sum(-1, keepdim=True) > 1e-9)
            elif mode == "local":   # control without the flow's position: gate around the peak of these heads' average
                peak = F.one_hot(own.mean(0).argmax(-1), self.n).float().view(-1, 1, *self.grid)
                kept = own * (F.max_pool2d(peak, 5, 1, 2).flatten(1) > 0)
                change = conf * (mass * kept / kept.sum(-1, keepdim=True).clamp_min(1e-9) - own) * (kept.sum(-1, keepdim=True) > 1e-9)
            v = value[b, -self.n:].transpose(0, 1)[on].float()
            out[b, person] += _scatter_heads(alpha[on, None, None] * (change @ v), on).to(out.dtype)
        return out

    @torch.no_grad()
    def forward(self, x, cond, t, text):
        """x (B, N, 128), cond (B, 3, N, 128), t (B,)."""
        with torch.autocast(self.device, torch.bfloat16, enabled=self.amp):
            return self.tr(
                hidden_states=torch.cat([x, cond.flatten(1, 2)], 1), encoder_hidden_states=text.expand(len(x), -1, -1),
                timestep=t, img_ids=self.img_ids, txt_ids=self.txt_ids, return_dict=False)[0][:, :self.n].float()

    def generate(self, cond, text, seeds, steps=28, control=None, callback=None):
        """Same noise and schedule as Jepa-VTON's generate."""
        s = torch.linspace(1., 1. / steps, steps)
        mu = torch.tensor(compute_empirical_mu(self.n, steps)).exp()
        s = torch.cat([mu / (mu + 1 / s - 1), torch.zeros(1)]).to(self.device)
        x = torch.stack([torch.randn((self.n, cond.shape[-1]), generator=torch.Generator().manual_seed(i)) for i in seeds])
        x, self.control = x.to(self.device), control
        try:
            for i in range(steps):
                self._step = i
                x = x + (s[i + 1] - s[i]) * self(x, cond, s[i].expand(len(x)), text)
                if callback:
                    callback(i)
        finally:
            self.control = None
        return x


def load_flux(folder, grid, lora=None, device="cuda", resident=0):
    config = Flux2Transformer2DModel.load_config(f"{folder}/transformer")
    with torch.device("meta"):
        tr = Flux2Transformer2DModel.from_config(config)
    state = {}
    for f in glob.glob(f"{folder}/transformer/*.safetensors"):
        with safe_open(f, "pt") as fh:  # memory-mapped: pages can be dropped when RAM is short
            state.update({k: fh.get_tensor(k) for k in fh.keys()})
    tr.load_state_dict(state, assign=True)
    return TryOn(tr, grid, lora, device, resident)


class VAE:
    def __init__(self, folder, device="cuda", dtype=torch.float32):
        self.vae = AutoencoderKLFlux2.from_pretrained(folder, subfolder="vae", torch_dtype=dtype).to(device).eval()
        self.vae.requires_grad_(False)
        self.device, self.dtype, bn = device, dtype, self.vae.bn
        self.mean = bn.running_mean.view(1, -1, 1, 1)
        self.std = (bn.running_var.view(1, -1, 1, 1) + self.vae.config.batch_norm_eps).sqrt()

    @torch.no_grad()
    def encode(self, x):
        z = self.vae.encode(x.to(self.device, self.dtype)).latent_dist.mode()
        return ((Flux2KleinPipeline._patchify_latents(z) - self.mean) / self.std).flatten(2).transpose(1, 2).float()

    @torch.no_grad()
    def decode(self, tokens, grid):
        z = tokens.transpose(1, 2).unflatten(2, tuple(grid)).to(self.device, self.dtype)
        z = Flux2KleinPipeline._unpatchify_latents(z * self.std + self.mean)
        return self.vae.decode(z, return_dict=False)[0].float().clamp(-1, 1)
