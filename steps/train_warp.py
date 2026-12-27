"""B2.2: train the warp network on the SIFT matches.

OUT/warp.pt: weights with the lowest error on held-out pairs. OUT/holdout.json: those pairs (10%), also used by steps/probe.py.
"""
import _path  # noqa: F401
import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from flow_vton import data
from flow_vton.warpnet import WarpNet, match_error, match_loss


def augment(x, pq):
    """Mirror both images; move, scale and turn the garment photo; shift its colours. The targets follow."""
    x, p, q = x.float() / 255, pq[:, 0].clone(), pq[:, 1].clone()
    b, dev = len(x), x.device
    u = lambda lo, hi, *s: torch.empty(b, *s, device=dev).uniform_(lo, hi)
    f = torch.rand(b, device=dev) < .5
    x[f], p[f, :, 0], q[f, :, 0] = x[f].flip(3), 1 - p[f, :, 0], 1 - q[f, :, 0]
    s, a, t, ratio = u(.85, 1.15), u(-.12, .12), u(-.08, .08, 2), 3 / 4
    rot = torch.stack([torch.stack([a.cos(), -a.sin() / ratio], 1), torch.stack([a.sin() * ratio, a.cos()], 1)], 1) * s[:, None, None]
    q = (q - .5) @ rot.transpose(1, 2) + .5 + t[:, None]
    inv = torch.linalg.inv(rot)
    grid = F.affine_grid(torch.cat([inv, -(inv @ (2 * t)[..., None])], 2), (b, 4, *data.WARP_SIZE), align_corners=False)
    g = F.grid_sample(torch.cat([1 - x[:, 6:9], x[:, 9:10]], 1), grid, align_corners=False)   # white stays white outside the photo
    x[:, 6:9], x[:, 9:10] = ((1 - g[:, :3]) * u(.6, 1.2, 3, 1, 1)).clamp(0, 1), g[:, 3:]
    return x, torch.stack([p, q], 1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--matches", default="cache/matches")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=4e-4)
    a = ap.parse_args()
    torch.manual_seed(0)
    out, files, rng = Path(a.out), data.Files("train"), np.random.default_rng(0)
    out.mkdir(parents=True, exist_ok=True)
    found = {n: data.load_matches(a.matches, n) for n in data.split_names("train") if (Path(a.matches) / f"{n}.npz").exists()}
    names = [n for n, (p, _) in found.items() if len(p) >= 15]
    k = max(1, len(names) // 10)
    (out / "holdout.json").write_text(json.dumps(names[:k]))
    with ThreadPoolExecutor(8) as ex:
        x = torch.stack(list(ex.map(lambda n: data.warp_input(files.inputs(n, (512, 384))), names)))
    pick = lambda n: rng.choice(len(found[n][0]), data.MATCHES, replace=len(found[n][0]) < data.MATCHES)
    pq = torch.from_numpy(np.stack([np.stack([m[i] for m in found[n]]) for n in names for i in [pick(n)]])).float().cuda()
    net = WarpNet().cuda()
    opt = torch.optim.AdamW(net.parameters(), a.lr, weight_decay=.05)
    train = torch.arange(k, len(names))
    batch = min(a.batch, len(train))
    steps = a.epochs * (len(train) // batch)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps, pct_start=.1)
    print(len(train), "training pairs,", k, "held out,", steps, "steps", flush=True)
    best, t0 = float("inf"), time.time()
    for ep in range(1, a.epochs + 1):
        net.train()
        for i in train[torch.randperm(len(train))].split(batch):
            if len(i) == batch:
                xi, pi = augment(x[i].cuda(), pq[i])
                loss = match_loss(net(xi), pi)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
                opt.step(), sch.step()
        if ep % 5 == 0 or ep == a.epochs:
            net.eval()
            with torch.no_grad():
                e = torch.cat([match_error(net(x[i:i + 32][: k - i].cuda().float() / 255), pq[i:min(i + 32, k)]) for i in range(0, k, 32)]).median(1).values
            print(f"epoch {ep}: held-out median error {e.median():.1f} px at 512x384, {time.time() - t0:.0f} s", flush=True)
            if e.median() < best:
                best = e.median()
                torch.save(net.state_dict(), out / "warp.pt")
    print(f"best {best:.1f} px -> {out / 'warp.pt'}")
