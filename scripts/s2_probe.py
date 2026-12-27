"""Where does the model itself look, block by block, compared with the teacher flow? One forward pass on the noised real photo."""
import json, sys, time
from pathlib import Path
import cv2, numpy as np, torch
R = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R), str(R / "scripts")]
from flow_vton import data
from flow_vton.attention import flow_to_attention
from flow_vton.model import VAE, load_flux
from flow_vton.teacher import teacher
from s2_oracle import FOLDERS, GRID, image

names = json.load(open(R / "results/garments.json"))["dev"][int(sys.argv[2]):][:2]  # two fit in 4 GB
# sanity: colours carried by the attention itself must look like the person
tiles = []
for n in names:
    p, c, *_ = data.pair(n)
    a, conf = flow_to_attention(*teacher(n), (data.H, data.W))
    mean = lambda im: torch.from_numpy(cv2.resize(im, (24, 32), interpolation=cv2.INTER_AREA)).float().view(768, 3)
    o = (a @ mean(c) + (1 - conf)[:, None] * 255).view(32, 24, 3).numpy().astype(np.uint8)
    tiles.append(np.hstack([cv2.resize(x, (240, 320), interpolation=0) for x in (mean(p).view(32, 24, 3).numpy().astype(np.uint8), o)]))
cv2.imwrite(sys.argv[1], np.hstack(tiles))

vae = VAE(R / "weights/flux2")
cond = torch.stack([vae.encode(torch.stack([image(f, n) for f in FOLDERS])) for n in names]).cuda()
x0 = torch.cat([vae.encode(image("image", n)[None]) for n in names]).cuda()
del vae; torch.cuda.empty_cache()
lora = torch.load(data.OLD / "runs/hf-first-trial/runs/R0_s1/last.pt", map_location="cpu", weights_only=False)["lora"]
m, text = load_flux(R / "weights/flux2", GRID, lora), torch.load(R / "cache/prompt.pt").cuda()
T = [flow_to_attention(*teacher(n), (data.H, data.W)) for n in names]
yx = torch.cartesian_prod(torch.arange(32), torch.arange(24)).float().cuda()
res = {}
def probe(b, block, att):
    a, c = (t.cuda() for t in T[b]); on = c > .9
    p = att[:, on]; mass = p.sum(-1); p = p / mass[..., None]; target = (a[on] @ yx) / c[on, None]
    near = (torch.cdist(target, yx) <= 1.5)
    res.setdefault(block, []).append(torch.stack([mass.mean(1), near.gather(1, p.argmax(-1).T).float().mean(0), (p * near).sum(-1).mean(1)], 1).cpu())
noise = torch.randn(x0.shape, generator=torch.Generator().manual_seed(0)).cuda()
score = []
for t in (.3, .8):
    res.clear(); m.probe = probe; tt = torch.full((len(names),), t).cuda()
    m((1 - t) * x0 + t * noise, cond, tt, text); m.probe = None
    score.append(torch.stack([torch.stack(res[b]).mean(0) for b in range(25)]))
score = torch.stack(score).mean(0)  # blocks, heads, (garment mass, peak right, share right)
torch.save(score, R / f"cache/head_scores_{sys.argv[2]}.pt")
