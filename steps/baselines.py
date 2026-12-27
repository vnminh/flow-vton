"""B5 and B6: CatVTON, Leffa and IDM-VTON on exactly the same items and masks as our model, with or without our gate.

    baselines.py --model catvton --out DIR [--warp WARP --heads HEADS]         images
    baselines.py --model catvton --probe --holdout runs/b2/holdout.json --out HEADS  choose the heads to gate
All three concatenate the garment tokens to the person tokens in the self-attention of a Stable Diffusion U-Net, so one hook fits all.
Their own default number of steps and guidance are used. Results are not pasted back onto the photo, as for our model.
"""
import _path  # noqa: F401
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from flow_vton import data
from flow_vton.cli import arguments, controller, noise_seed, save, todo
from flow_vton.gate import SDPA, Controller, grid_of

CODE, WEIGHTS = data.REPO / "third_party", data.REPO / "weights"


class Hooked(torch.nn.Module):
    """Runs the model's own attention processor, but sends its attention kernel through the controller."""

    def __init__(self, name, inner, control):
        super().__init__()
        self.name, self.inner, self.control = name, inner, control

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, temb=None, *args, **kwargs):
        def kernel(q, k, v, attn_mask=None, dropout_p=0., is_causal=False, **kw):
            n = q.shape[2] // 2         # [person | garment]
            return self.control.attend(self.name, q, k, v, slice(0, n), slice(n, None), grid_of(n))
        F.scaled_dot_product_attention = kernel
        try:
            return self.inner(attn, hidden_states, encoder_hidden_states, attention_mask, temb, *args, **kwargs)
        finally:
            F.scaled_dot_product_attention = SDPA


def hook(unet, control):
    unet.set_attn_processor({n: Hooked(n, p, control) if n.endswith("attn1.processor") else p for n, p in unet.attn_processors.items()})


def rgb(bgr):
    return Image.fromarray(bgr[..., ::-1].copy())


def grey(mask):
    return Image.fromarray(mask.astype(np.uint8) * 255)


class CatVTON:
    steps, cfg = 50, 2.5

    def __init__(self, size):
        sys.path.insert(0, str(CODE / "CatVTON"))
        from model.pipeline import CatVTONPipeline
        base = WEIGHTS / "sd-inpainting"
        self.pipe = CatVTONPipeline(base_ckpt=str(base) if base.exists() else "booksforcharlie/stable-diffusion-inpainting",
                                    attn_ckpt=str(WEIGHTS / "catvton"), attn_ckpt_version="vitonhd" if size[0] == 512 else "mix",
                                    weight_dtype=torch.bfloat16, device="cuda", skip_safety_check=True)
        self.unet, self.size = self.pipe.unet, size

    def __call__(self, people, batch, items, split, seed, steps, cfg):
        t = lambda im: data.to_tensor(im)
        mask = torch.stack([torch.from_numpy(d["hidden"])[None].float() for d in batch])
        return self.pipe(torch.stack([t(p) for p in people]), torch.stack([t(d["garment"]) for d in batch]), mask, num_inference_steps=steps,
                         guidance_scale=cfg, height=self.size[0], width=self.size[1], generator=torch.Generator("cuda").manual_seed(noise_seed(items[0], seed) % 2 ** 31))


class Leffa:
    steps, cfg = 50, 2.5

    def __init__(self, size):
        sys.path.insert(0, str(CODE / "Leffa"))
        from leffa.inference import LeffaInference
        from leffa.model import LeffaModel
        from leffa.transform import LeffaTransform
        w = WEIGHTS / "leffa"
        model = LeffaModel(pretrained_model_name_or_path=str(w / "stable-diffusion-inpainting"), pretrained_model=str(w / "virtual_tryon.pth"), dtype="float16")
        self.run, self.unet, self.transform = LeffaInference(model=model), model.unet, LeffaTransform(*size)

    def __call__(self, people, batch, items, split, seed, steps, cfg):
        x = self.transform({"src_image": [rgb(p) for p in people], "ref_image": [rgb(d["garment"]) for d in batch],
                            "mask": [grey(d["hidden"]) for d in batch], "densepose": [rgb(d["densepose"]) for d in batch]})
        seed = noise_seed(items[0], seed) % 2 ** 31
        torch.manual_seed(seed)         # their pipeline draws the first noise from the global generator
        return self.run(x, num_inference_steps=steps, guidance_scale=cfg, seed=seed)["generated_image"]


class IDM:
    steps, cfg = 30, 2.
    BAD = "monochrome, lowres, bad anatomy, worst quality, low quality"

    def __init__(self, size):
        sys.path.insert(0, str(CODE / "IDM-VTON"))
        from diffusers import AutoencoderKL, DDPMScheduler
        from src.tryon_pipeline import StableDiffusionXLInpaintPipeline
        from src.unet_hacked_garmnet import UNet2DConditionModel as GarmentNet
        from src.unet_hacked_tryon import UNet2DConditionModel as TryonNet
        from transformers import (AutoTokenizer, CLIPImageProcessor, CLIPTextModel, CLIPTextModelWithProjection, CLIPVisionModelWithProjection)
        w, half = str(WEIGHTS / "idm"), dict(torch_dtype=torch.float16)
        part = lambda c, folder, **kw: c.from_pretrained(w, subfolder=folder, **kw)
        self.unet, self.clip = part(TryonNet, "unet", **half), CLIPImageProcessor()
        self.pipe = StableDiffusionXLInpaintPipeline.from_pretrained(
            w, unet=self.unet, vae=part(AutoencoderKL, "vae", **half), feature_extractor=self.clip, text_encoder=part(CLIPTextModel, "text_encoder", **half),
            text_encoder_2=part(CLIPTextModelWithProjection, "text_encoder_2", **half), tokenizer=part(AutoTokenizer, "tokenizer", use_fast=False),
            tokenizer_2=part(AutoTokenizer, "tokenizer_2", use_fast=False), scheduler=part(DDPMScheduler, "scheduler"),
            image_encoder=part(CLIPVisionModelWithProjection, "image_encoder", **half), unet_encoder=part(GarmentNet, "unet_encoder", **half), **half).to("cuda")
        self.pipe.unet_encoder.to("cuda", torch.float16)
        self.pipe.set_progress_bar_config(disable=True)
        self.size, self.tags = size, {}

    def words(self, garment, split):
        """The garment description used in their paper, from the tag files of their repository."""
        which = "test" if split == "test" else "train"
        if which not in self.tags:
            table = {}
            for entries in json.loads((CODE / f"IDM-VTON/vitonhd_{which}_tagged.json").read_text()).values():
                for e in entries:
                    tag = {t["tag_name"]: t["tag_category"] for t in e["tag_info"]}
                    table[e["file_name"]] = "".join(f"{tag[k]} " for k in ("sleeveLength", "neckLine", "item") if tag.get(k))
            self.tags[which] = table
        return self.tags[which].get(f"{garment}.jpg", "shirts")

    def __call__(self, people, batch, items, split, seed, steps, cfg):
        words = [self.words(x.split("+")[-1], split) for x in items]
        stack = lambda ims: torch.stack([data.to_tensor(im) for im in ims])
        clip = torch.cat([self.clip(images=rgb(d["garment"]), return_tensors="pt").pixel_values for d in batch])
        with torch.inference_mode(), torch.autocast("cuda", torch.float16):
            text = dict(num_images_per_prompt=1, negative_prompt=[self.BAD] * len(items))
            pos, neg, pool, neg_pool = self.pipe.encode_prompt(["model is wearing a " + w for w in words], do_classifier_free_guidance=True, **text)
            cloth = self.pipe.encode_prompt(["a photo of " + w for w in words], do_classifier_free_guidance=False, **text)[0]
            return self.pipe(prompt_embeds=pos, negative_prompt_embeds=neg, pooled_prompt_embeds=pool, negative_pooled_prompt_embeds=neg_pool,
                             num_inference_steps=steps, generator=[torch.Generator("cuda").manual_seed(noise_seed(x, seed)) for x in items], strength=1., pose_img=stack([d["densepose"] for d in batch]),
                             text_embeds_cloth=cloth, cloth=stack([d["garment"] for d in batch]).to("cuda"),
                             mask_image=torch.stack([torch.from_numpy(d["hidden"])[None].float() for d in batch]), image=stack(people) / 2 + .5,
                             height=self.size[0], width=self.size[1], guidance_scale=cfg, ip_adapter_image=clip)[0]


MODELS = {"catvton": CatVTON, "leffa": Leffa, "idm": IDM}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    arguments(ap)
    ap.add_argument("--model", choices=MODELS, required=True)
    ap.add_argument("--steps", type=int, default=0, help="0: the authors' default")
    ap.add_argument("--cfg", type=float, default=0, help="0: the authors' default")
    ap.add_argument("--probe", action="store_true", help="choose heads and write them to --out")
    ap.add_argument("--holdout")
    ap.add_argument("--matches", default="cache/matches")
    ap.add_argument("--share", type=float, default=.3)
    ap.add_argument("--images", type=int, default=16)
    a = ap.parse_args()
    if a.probe:
        from probe import finish, pairs
        points = dict(pairs(a.holdout, a.matches, a.images))
        names, a.batch, a.split = list(points), 1, "train"
        control = Controller()
        control.mode = "probe"
    else:
        names, (control, aim) = todo(a), controller(a)
    if not names:
        return print("nothing to do")
    model, files = MODELS[a.model](a.size), data.Files(a.split)
    if control:
        hook(model.unet, control)
    steps, cfg = a.steps or (12 if a.probe else model.steps), a.cfg or model.cfg
    for k in range(0, len(names), a.batch):
        t0, part = time.time(), names[k:k + a.batch]
        batch = [files.inputs(x, a.size) for x in part]
        if a.probe:
            control.points = [points[part[0]]]
        elif control:
            aim(batch)
        images = model([files.person(x, a.size) for x in part], batch, part, a.split, a.seed, steps, cfg)
        if not a.probe:
            for x, im in zip(part, images):
                save(Path(a.out) / f"{x}.png", np.array(im.convert("RGB"))[..., ::-1])
        print(f"{k + len(part)}/{len(names)}, {(time.time() - t0) / len(part):.1f} s/image, {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB", flush=True)
    if a.probe:
        finish(control, a.share, a.out)


if __name__ == "__main__":
    main()
