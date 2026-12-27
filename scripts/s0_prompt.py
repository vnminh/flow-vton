"""Encode the fixed prompt once, on the CPU. FLUX uses hidden states 9, 18, 27, so 28 of the 36 layers are enough
(one extra layer because the last one is followed by the final norm)."""
from pathlib import Path

import torch
from diffusers.pipelines.flux2.pipeline_flux2_klein import Flux2KleinPipeline
from transformers import AutoConfig, AutoTokenizer, Qwen3ForCausalLM

R = Path(__file__).resolve().parents[1]
PROMPT = "A person wearing the garment from the last reference image, photo, studio lighting"
F = R / "weights/flux2"
cfg = AutoConfig.from_pretrained(F / "text_encoder")
cfg.num_hidden_layers = 28
if getattr(cfg, "layer_types", None):
    cfg.layer_types = cfg.layer_types[:28]
enc = Qwen3ForCausalLM.from_pretrained(F / "text_encoder", config=cfg, dtype=torch.bfloat16)
out = Flux2KleinPipeline._get_qwen3_prompt_embeds(enc, AutoTokenizer.from_pretrained(F / "tokenizer"), PROMPT, max_sequence_length=64)
(R / "cache").mkdir(exist_ok=True)
torch.save(out.detach().float(), R / "cache/prompt.pt")
print(out.shape, out.float().std())
