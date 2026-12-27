"""FLUX.2 klein base 4B as a try-on model. Sequence: [text | noisy person | agnostic | DensePose | garment].

Only the attention weights are trained (Q, K, V and output projections). The single-stream blocks fuse Q, K, V with the
MLP in one matrix; it is split, so that the MLP stays frozen.
"""
import types
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import AutoencoderKLFlux2, Flux2Transformer2DModel
from diffusers.pipelines.flux2.pipeline_flux2_klein import Flux2KleinPipeline, compute_empirical_mu

from .data import REPO

FOLDER, PATCH, TEXT = REPO / "weights/flux2", 16, 64
CONDITIONS = ("agnostic", "densepose", "garment")
PROMPT = "A person wearing the garment from the last reference image, photo, studio lighting"
DOUBLE = ("to_q", "to_k", "to_v", "to_out.0", "add_q_proj", "add_k_proj", "add_v_proj", "to_add_out")


class Split(nn.Module):
    """Linear layer without bias whose attention part (rows or columns) is trainable and whose MLP part is frozen."""

    def __init__(self, weight, n, by_rows):
        super().__init__()
        self.by_rows = by_rows
        a, b = (weight[:n], weight[n:]) if by_rows else (weight[:, :n], weight[:, n:])
        self.attn = nn.Parameter(a.detach().float().clone())
        self.mlp = nn.Parameter(b.detach().clone(), requires_grad=False)

    def forward(self, x):
        if self.by_rows:
            return torch.cat([F.linear(x, self.attn), F.linear(x, self.mlp)], -1)
        n = self.attn.shape[1]
        return F.linear(x[..., :n], self.attn) + F.linear(x[..., n:], self.mlp)


def with_dispatch(processor, fn):
    """The library's own attention processor, with its attention kernel replaced by fn."""
    call = type(processor).__call__
    mine = types.FunctionType(call.__code__, {**call.__globals__, "dispatch_attention_fn": fn}, call.__name__, call.__defaults__, call.__closure__)
    mine.__kwdefaults__, mine.__annotations__ = call.__kwdefaults__, call.__annotations__
    return type("Controlled", (type(processor),), {"__call__": mine})()


class FluxTryOn(nn.Module):
    def __init__(self, transformer, size, weight=None, train=False):
        super().__init__()
        self.tr = transformer.requires_grad_(False)
        self.grid = size[0] // PATCH, size[1] // PATCH
        self.n = self.grid[0] * self.grid[1]
        self.blocks = {f"double.{i}": b for i, b in enumerate(transformer.transformer_blocks)}
        self.blocks |= {f"single.{i}": b for i, b in enumerate(transformer.single_transformer_blocks)}
        self.lora = None
        self.control, self.stock = None, {n: b.attn.processor for n, b in self.blocks.items()}
        if weight:
            self.load(weight)
        if train:
            self._make_trainable()
            transformer.enable_gradient_checkpointing()
        h, w = self.grid
        image = lambda t: torch.cartesian_prod(torch.tensor([t]), torch.arange(h), torch.arange(w), torch.arange(1))
        zero = torch.arange(1)
        self.register_buffer("img_ids", torch.cat([image(10 * i) for i in range(len(CONDITIONS) + 1)]), persistent=False)
        self.register_buffer("txt_ids", torch.cartesian_prod(zero, zero, zero, torch.arange(TEXT)), persistent=False)

    # ---- weights ----
    def _slots(self):
        """(name, module, leaf, rows or columns that belong to the attention or None for all)."""
        for n, b in self.blocks.items():
            if n.startswith("double"):
                for leaf in DOUBLE:
                    yield f"{n}.{leaf}", b.attn, leaf, None, True
            else:
                yield f"{n}.qkv", b.attn, "to_qkv_mlp_proj", 3 * b.attn.inner_dim, True
                yield f"{n}.out", b.attn, "to_out", b.attn.inner_dim, False

    def load(self, path):
        """A checkpoint of steps/train.py, or the older LoRA checkpoint R0."""
        s = torch.load(path, map_location="cpu", weights_only=False) if not isinstance(path, dict) else path
        with torch.no_grad():
            for key, a in (s.get("lora") or {}).items():
                if ".lora_A." in key:
                    w = self.tr.get_submodule(key.split(".lora_A.")[0]).weight
                    b = s["lora"][key.replace("lora_A", "lora_B")]
                    dev = "cuda" if torch.cuda.is_available() else "cpu"
                    w.copy_(w.to(dev).float() + b.to(dev).float() @ a.to(dev).float())
            if s.get("attn"):
                for name, module, leaf, n, by_rows in self._slots():
                    w = module.get_submodule(leaf).weight
                    (w if n is None else w[:n] if by_rows else w[:, :n]).copy_(s["attn"][name])
        self.lora = s.get("lora")   # the frozen MLP keeps its LoRA part, needed to rebuild the model
        if not s.get("lora") and not s.get("attn"):
            raise ValueError("the checkpoint holds no try-on weights")

    def _make_trainable(self):
        for _, module, leaf, n, by_rows in self._slots():
            layer = module.get_submodule(leaf)
            if layer.bias is not None:
                raise NotImplementedError(f"{leaf} has a bias")
            if n is None:
                layer.weight = nn.Parameter(layer.weight.detach().float())
            else:
                setattr(module, leaf, Split(layer.weight, n, by_rows))

    def trainable(self):
        """{name: parameter}"""
        return {name: (m.get_submodule(leaf).attn if n else m.get_submodule(leaf).weight) for name, m, leaf, n, _ in self._slots()}

    def checkpoint(self, weights):
        """weights: {name: tensor} with the names of trainable(). What load() reads back."""
        return {"lora": self.lora, "attn": {n: w.detach().to("cpu", torch.bfloat16) for n, w in weights.items()}}

    # ---- attention ----
    def set_control(self, control=None, every=False):
        """Install the controller in the layers it gates (every=True: in all layers, for probing)."""
        self.control = control
        for n, b in self.blocks.items():
            use = control is not None and (every or n in control.heads)
            b.attn.set_processor(with_dispatch(self.stock[n], self._attention(n)) if use else self.stock[n])

    def _attention(self, name):
        def fn(query, key, value, attn_mask=None, **kw):
            q, k, v = (t.transpose(1, 2) for t in (query, key, value))
            return self.control.attend(name, q, k, v, slice(TEXT, TEXT + self.n), slice(TEXT + 3 * self.n, None), self.grid).transpose(1, 2)
        return fn

    def compile_blocks(self):
        """Call after set_control: only blocks without control are compiled."""
        for n, b in self.blocks.items():
            if b.attn.processor is self.stock[n]:
                b.compile()

    # ---- use ----
    def forward(self, x, cond, t, text):
        """x (B, N, 128), cond (B, 3, N, 128), t (B,) in 0..1. Returns the velocity (B, N, 128)."""
        if self.control and self.control.mode == "gate":
            self.control.regions.get(self.grid)      # before the blocks: gradient checkpointing must not see it computed inside one
        return self.tr(hidden_states=torch.cat([x, cond.flatten(1, 2)], 1), encoder_hidden_states=text.expand(len(x), -1, -1), timestep=t,
                       img_ids=self.img_ids, txt_ids=self.txt_ids, return_dict=False)[0][:, :self.n]

    @torch.no_grad()
    def generate(self, cond, text, seeds, steps=28, cfg=1.):
        """Euler sampling with the schedule of Flux2KleinPipeline. cfg > 1 needs a model trained with garment dropout."""
        device = cond.device
        s = torch.linspace(1., 1. / steps, steps)
        mu = torch.tensor(compute_empirical_mu(self.n, steps)).exp()
        s = torch.cat([mu / (mu + 1 / s - 1), torch.zeros(1)]).to(device)
        x = torch.stack([torch.randn((self.n, cond.shape[-1]), generator=torch.Generator().manual_seed(i)) for i in seeds]).to(device)
        if cfg != 1:
            cond = torch.cat([drop_garment(cond, slice(None)), cond])
        for a, b in zip(s[:-1], s[1:]):
            with torch.autocast(device.type, torch.bfloat16):
                v = self(torch.cat([x, x]) if cfg != 1 else x, cond, a.expand(len(cond)), text).float()
            if cfg != 1:
                free, v = v.chunk(2)
                v = free + cfg * (v - free)
            x = x + (b - a) * v
        return x


def drop_garment(cond, which):
    cond = cond.clone()
    cond[which, -1] = 0
    return cond


def load_flux(size, weight=None, train=False, device="cuda"):
    tr = Flux2Transformer2DModel.from_pretrained(FOLDER, subfolder="transformer", torch_dtype=torch.bfloat16)
    return FluxTryOn(tr, size, weight, train).to(device)


def load_text(device="cuda"):
    return torch.load(REPO / "weights/prompt.pt", weights_only=True).to(device)


def encode_prompt():
    """The prompt never changes: encoded once, on the CPU (layers 9, 18 and 27 are used, so 28 layers are enough)."""
    from transformers import AutoConfig, AutoTokenizer, Qwen3ForCausalLM
    cfg = AutoConfig.from_pretrained(FOLDER / "text_encoder")
    cfg.num_hidden_layers = 28
    if getattr(cfg, "layer_types", None):
        cfg.layer_types = cfg.layer_types[:28]
    enc = Qwen3ForCausalLM.from_pretrained(FOLDER / "text_encoder", config=cfg, dtype=torch.bfloat16)
    tok = AutoTokenizer.from_pretrained(FOLDER / "tokenizer")
    return Flux2KleinPipeline._get_qwen3_prompt_embeds(enc, tok, PROMPT, max_sequence_length=TEXT).detach().float()


class VAE:
    """Images in [-1, 1] <-> normalised tokens (B, N, 128)."""

    def __init__(self, device="cuda", dtype=torch.float32):
        self.vae = AutoencoderKLFlux2.from_pretrained(FOLDER, subfolder="vae", torch_dtype=dtype).to(device).eval().requires_grad_(False)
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
