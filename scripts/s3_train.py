"""Step 3: train the warp network on SIFT matches of the training pairs, then measure it on validation garments.

    s3_train.py [--epochs 60] [--limit N]
Targets: median error <= 16 px (at 512x384). Validation garments are only used for the final numbers; 10% of the
training pairs are held out to choose the checkpoint.
"""
import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R))
from flow_vton import data
from flow_vton.warpnet import SIZE, WarpNet, bend, sample

M, PX = 128, torch.tensor([data.W, data.H]).float()


def inputs(name, garment=None):
    """10 channels, uint8, 256x192: agnostic, DensePose, garment, garment mask."""
    read = lambda f, flag=1: cv2.resize(cv2.imread(str(data.DATA / f), flag), SIZE[::-1], interpolation=cv2.INTER_AREA)
    g = garment or name
    m = read(f"cloth-mask/{g}.jpg", 0)[..., None]
    return np.concatenate([read(f"agnostic-v3.2/{name}.jpg"), read(f"image-densepose/{name}.jpg"), read(f"cloth/{g}.jpg"), m], 2)


def load(names):
    with ThreadPoolExecutor(8) as ex:
        return torch.from_numpy(np.stack(list(ex.map(inputs, names)))).permute(0, 3, 1, 2)


def matches(names, folder, keys, rng=np.random.default_rng(0)):
    """M matches per pair (repeated when there are fewer), in 0..1."""
    out = []
    for n in names:
        d = np.load(R / folder / f"{n}.npz")
        p, q = d[keys[0]], d[keys[1]]
        i = rng.choice(len(p), M, replace=len(p) < M)
        out.append(np.stack([p[i], q[i]]))
    return torch.from_numpy(np.float32(np.stack(out))) / PX


def augment(x, pq):
    """Mirror, move/scale/turn the garment photo and shift colours; the targets follow."""
    x, p, q = x.clone(), pq[:, 0].clone(), pq[:, 1].clone()
    b, g = len(x), x.device
    f = torch.rand(b, device=g) < .5
    x[f], p[f, :, 0], q[f, :, 0] = x[f].flip(3), 1 - p[f, :, 0], 1 - q[f, :, 0]
    s, a = torch.empty(b, device=g).uniform_(.85, 1.15), torch.empty(b, device=g).uniform_(-.12, .12)
    t = torch.empty(b, 2, device=g).uniform_(-.08, .08)
    asp = data.W / data.H
    rot = torch.stack([torch.stack([a.cos(), -a.sin() / asp], 1), torch.stack([a.sin() * asp, a.cos()], 1)], 1) * s[:, None, None]
    q = (q - .5) @ rot.transpose(1, 2) + .5 + t[:, None]      # new place of each garment point
    inv = torch.linalg.inv(rot)
    grid = F.affine_grid(torch.cat([inv, -(inv @ (2 * t)[..., None])], 2), (b, 4, *SIZE), align_corners=False)
    bright = 1 - x[:, 6:9]                                     # white background stays white outside the photo
    x[:, 6:10] = F.grid_sample(torch.cat([bright, x[:, 9:]], 1), grid, align_corners=False)
    x[:, 6:9] = 1 - x[:, 6:9]
    k = torch.empty(b, 3, 1, 1, device=g).uniform_(.6, 1.2)
    x[:, 6:9] = (x[:, 6:9] * k).clamp(0, 1)
    return x, p, q


def errors(net, x, pq):
    net.eval()
    with torch.no_grad():
        f = torch.cat([net(b[:, :6], b[:, 6:]) for b in (x[i:i + 32].cuda().float() / 255 for i in range(0, len(x), 32))])
    e = ((sample(f, pq[:, 0].cuda()) - pq[:, 1].cuda()) * PX.cuda()).norm(dim=2)
    net.train()
    return e.median(1).values.cpu().numpy(), e.quantile(.9, 1).cpu().numpy()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--out", default="weights/warpnet.pt")
    a = ap.parse_args()
    torch.manual_seed(0)
    done = R / "cache/train_matches"
    names = [n for n in data.split()["train"] if (done / f"{n}.npz").exists() and len(np.load(done / f"{n}.npz")["p"]) >= 15][:a.limit]
    x, pq = load(names), matches(names, "cache/train_matches", "pq")
    k = max(1, len(names) // 10)
    hx, hpq, x, pq = x[:k], pq[:k], x[k:], pq[k:]
    net = WarpNet().cuda()
    opt = torch.optim.AdamW(net.parameters(), 4e-4, weight_decay=.05)
    steps = a.epochs * (len(x) // 32)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-4, total_steps=steps, pct_start=.1)
    print(len(x), "training pairs,", k, "held out,", steps, "steps", flush=True)
    best, t0 = 1e9, time.time()
    for ep in range(a.epochs):
        for i in torch.randperm(len(x)).split(32):
            if len(i) < 32:
                continue
            b, p, q = augment(x[i].cuda().float() / 255, pq[i].cuda())
            f = net(b[:, :6], b[:, 6:])
            e = ((sample(f, p) - q) * PX.cuda()).norm(dim=2)
            loss = (e / (1 + e / 32)).mean() / 16 + 3 * bend(f)  # far-off matches count less
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
            opt.step(), sch.step()
        if ep % 5 == 4 or ep == a.epochs - 1:
            m, _ = errors(net, hx, hpq)
            print(f"epoch {ep + 1}: held-out median {np.median(m):.1f} px, <=16 px {(m <= 16).mean():.0%}, {time.time() - t0:.0f} s", flush=True)
            if np.median(m) < best:
                best = np.median(m)
                torch.save(net.state_dict(), R / a.out)
    net.load_state_dict(torch.load(R / a.out, weights_only=True))
    g = data.groups()
    val = [n for n in g if len(np.load(R / f"cache/matches/{n}.npz")["sp"]) >= 40]
    m, p90 = errors(net, load(val), matches(val, "cache/matches", ("sp", "sq")))
    for grp in ("text", "pattern", "plain"):
        s = np.array([g[n] == grp for n in val])
        print(f"validation {grp:8s} n={s.sum():3d} median {np.median(m[s]):5.1f} px, p90 {np.median(p90[s]):5.1f} px, <=16 px {(m[s] <= 16).mean():.0%}")
