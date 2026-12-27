"""Step 2: generate with R0 while the garment attention is replaced by the teacher flow. No training.

    s2_oracle.py --arms O0 O1 --names A B ... [--batch 4] [--steps 28]
Add r2 (patches kept around the target, default 1) or t0-5 (first and last controlled step) to an arm: GPh0.3r2, GPh0.3t0-5.
Arms: O0 untouched; G2 gate with hard counting; O1 soft shares; O2 hard counting; O1@0.5 strength; O1:5-24 blocks; O1h0.3 heads with at least 30% of their garment attention near the match; S own average head instead of the flow; G own attention kept only near the flow target; O4 flow of another garment pair; GP flow predicted by the warp network;
GA affine flow; L gate around the heads' own peak, no flow (only the covered area comes from the teacher);
O3-8 soft with a smooth random flow error of 8 px. All arms of a garment share the starting noise.
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R))
from flow_vton import data
from flow_vton.attention import flow_to_attention
from flow_vton.model import VAE, Control, load_flux
from flow_vton.teacher import teacher

GRID, FOLDERS = (data.H // 16, data.W // 16), ("agnostic-v3.2", "image-densepose", "cloth")


def person(name):
    return name.split("+")[0]


def garment(name):
    """Names are "person" (own garment) or "person+garment" (change of garment)."""
    return name.split("+")[-1]


def image(folder, name):
    name = garment(name) if folder == "cloth" else person(name)
    from PIL import Image  # same resampling as the training pipeline
    im = Image.open(data.DATA / f"{folder}/{name}.jpg").convert("RGB").resize((data.W, data.H), Image.LANCZOS)
    return torch.from_numpy(np.array(im)).permute(2, 0, 1).float() / 127.5 - 1


def flow_for(arm, name, names):
    if arm[1:2] == "4":  # O4, or G4 for the gate
        name = names[(names.index(name) + 1) % len(names)]
    if arm[1:2] == "P":
        return predicted(name)
    assert data.SCALE == 1, "the teacher flow is fitted at 512x384"
    c, v = teacher(name)
    if arm[1:2] == "A":  # best affine map of the teacher flow: is a bending warp needed at all?
        y, x = torch.where(v)
        b = torch.stack([x + .5, y + .5, torch.ones(len(x))], 1)
        a = torch.linalg.lstsq(b.double(), c[y, x].double()).solution.float()  # float32 drops the rank
        y, x = torch.meshgrid(torch.arange(data.H) + .5, torch.arange(data.W) + .5, indexing="ij")
        c = torch.stack([x, y, torch.ones_like(x)], -1) @ a
    m = re.match(r"[OG]3-(\d+)", arm)
    if m:
        g = np.random.default_rng(int(name[:5]))
        e = cv2.resize(g.standard_normal((6, 5, 2)).astype(np.float32), (data.W, data.H), interpolation=cv2.INTER_CUBIC)
        c = c + torch.from_numpy(e * float(m[1]) / np.linalg.norm(e, axis=-1).mean())
    return c, v


_net = {"weights": "weights/warpnet.pt"}


def predicted(name):
    """Flow guessed from the try-on inputs only. Valid: inside the painted-out area and landing on the garment."""
    from flow_vton.warpnet import WarpNet, sample
    from s3_train import inputs
    if "n" not in _net:
        _net["n"] = WarpNet().cuda().eval()
        _net["n"].load_state_dict(torch.load(R / _net["weights"], weights_only=True))
    x = torch.from_numpy(inputs(person(name), garment(name))).permute(2, 0, 1)[None].cuda().float() / 255
    y, z = torch.meshgrid((torch.arange(data.H) + .5) / data.H, (torch.arange(data.W) + .5) / data.W, indexing="ij")
    with torch.no_grad():
        c = sample(_net["n"](x[:, :6], x[:, 6:]), torch.stack([z, y], -1).view(1, -1, 2).cuda())[0].cpu()
    c = c.view(data.H, data.W, 2) * torch.tensor([data.W, data.H])
    grey = lambda f: cv2.resize(cv2.imread(str(data.DATA / f), 0), (data.W, data.H), interpolation=cv2.INTER_AREA)
    mask = f"agnostic-mask/{person(name)}_mask.png"  # name in the original archive
    mask = mask if (data.DATA / mask).exists() else f"agnostic-mask/{person(name)}.png"
    hidden, cloth = grey(mask) > 127, grey(f"cloth-mask/{garment(name)}.jpg").astype(np.float32) / 255
    on = cv2.remap(cloth, c[..., 0].numpy() - .5, c[..., 1].numpy() - .5, cv2.INTER_LINEAR) > .5
    return c, torch.from_numpy(hidden & on)


def control(jobs, names, blocks=25):
    N = GRID[0] * GRID[1]
    att, conf, strength = [], [], torch.zeros(len(jobs), blocks, 24)
    for b, (n, arm) in enumerate(jobs):
        if arm.startswith("O0"):
            att.append(torch.zeros(N, N)), conf.append(torch.zeros(N))
            continue
        a, c = flow_to_attention(*flow_for(arm, n, names), (data.H, data.W), soft=arm[1:2] != "2")
        att.append(a), conf.append(c)
        s, r = re.search(r"@([\d.]+)", arm), re.search(r":(\d+)-(\d+)", arm)
        lo, hi = (int(r[1]), int(r[2]) + 1) if r else (0, blocks)
        strength[b, lo:hi] = float(s[1]) if s else 1.
        h = re.search(r"h([\d.]+)", arm)  # only heads that already look at the matching place (scripts/s2_probe.py)
        if h:
            strength[b] *= torch.load(R / "cache/head_scores.pt")[..., 2] >= float(h[1])
    return Control(torch.stack(att).cuda(), torch.stack(conf).cuda(), strength,
                   [{"S": "self", "G": "gate", "L": "local"}.get(arm[0], "flow") for _, arm in jobs],
                   [int(m[1]) if (m := re.search(r"r(\d+)", arm)) else 1 for _, arm in jobs],
                   [(int(m[1]), int(m[2])) if (m := re.search(r"t(\d+)-(\d+)", arm)) else (0, 999) for _, arm in jobs])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", required=True)
    ap.add_argument("--names", nargs="+")
    ap.add_argument("--list", help="JSON list of names, instead of --names")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--steps", type=int, default=28)
    ap.add_argument("--resident", type=int, default=0)
    ap.add_argument("--out", default="results/s2")
    ap.add_argument("--warp", default="weights/warpnet.pt", help="warp network used by the GP arms")
    ap.add_argument("--seed", type=int, default=1234)
    a = ap.parse_args()
    _net["weights"] = a.warp
    a.names = a.names or json.loads((R / a.list).read_text())
    val = data.split()["val"]
    path = lambda n, arm: R / a.out / f"{arm.replace(':', '_')}/{n}.png"
    jobs = [(n, arm) for n in a.names for arm in a.arms if not path(n, arm).exists()]
    vae, cond = VAE(R / "weights/flux2"), {}
    for n in dict.fromkeys(n for n, _ in jobs):
        cond[n] = vae.encode(torch.stack([image(f, n) for f in FOLDERS])).cpu()
    vae.vae.cpu()
    lora = torch.load(data.OLD / "runs/hf-first-trial/runs/R0_s1/last.pt", map_location="cpu", weights_only=False)["lora"]
    model, text = load_flux(R / "weights/flux2", GRID, lora, resident=a.resident), torch.load(R / "cache/prompt.pt").cuda()
    for k in range(0, len(jobs), a.batch):
        part, t0 = jobs[k:k + a.batch], time.time()
        x = model.generate(torch.stack([cond[n] for n, _ in part]).cuda(), text, [a.seed + val.index(person(n)) for n, _ in part], a.steps,
                           control(part, a.names))
        torch.cuda.empty_cache()
        vae.vae.cuda()
        for (n, arm), z in zip(part, x):
            im = ((vae.decode(z[None], GRID)[0] + 1) * 127.5).round().byte().permute(1, 2, 0).cpu().numpy()
            path(n, arm).parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(path(n, arm)), im[..., ::-1])
        vae.vae.cpu()
        torch.cuda.empty_cache()
        print(part, f"{time.time() - t0:.0f} s, peak {torch.cuda.max_memory_allocated() / 1e9:.2f} GB", flush=True)
