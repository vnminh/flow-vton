"""Flow fitted on the real photo: an upper bound, never available for a new garment."""
import cv2
import numpy as np
import torch

from . import data, warp

WJ, LAM = .03, .001  # weight of V-JEPA matches, bending penalty: chosen on hidden matches (scripts/s1_matches.py)


def teacher(name, reach=24):
    """coords (H, W, 2) garment pixel of every person pixel, valid (H, W) bool, both on the CPU."""
    d = np.load(data.ROOT / f"flow-vton/cache/matches/{name}.npz")
    p, q = np.concatenate([d["sp"], d["jp"]]).astype(np.float32), np.concatenate([d["sq"], d["jq"]]).astype(np.float32)
    w = np.r_[np.ones(len(d["sp"])), np.full(len(d["jp"]), WJ)].astype(np.float32)
    f, r = warp.fit(*(torch.from_numpy(a).cuda() for a in (p, q, w)), (data.H, data.W), lam=LAM)
    y, x = torch.meshgrid(torch.arange(data.H) + .5, torch.arange(data.W) + .5, indexing="ij")
    c = f(torch.stack([x, y], -1).reshape(-1, 2).cuda()).view(data.H, data.W, 2).cpu()
    _, _, region, cmask = data.pair(name)
    far = np.ones((data.H, data.W), np.uint8)
    # a dense match can be a full robust radius off and still be informative about coverage
    ok = r.cpu().numpy() > np.where(w == 1, .25, .02)
    ij = p[ok].astype(int)
    far[ij[:, 1].clip(0, data.H - 1), ij[:, 0].clip(0, data.W - 1)] = 0
    near = cv2.distanceTransform(far, cv2.DIST_L2, 5) < reach
    dx, dy = torch.gradient(c, dim=1)[0], torch.gradient(c, dim=0)[0]
    det = (dx[..., 0] * dy[..., 1] - dx[..., 1] * dy[..., 0]).numpy()
    q = c.numpy()
    on = cv2.remap(cmask.astype(np.float32), q[..., 0] - .5, q[..., 1] - .5, cv2.INTER_LINEAR) > .5
    return c, torch.from_numpy(region & near & on & (det > .05))


def draw(name, c, valid):
    """person | garment warped by the flow where valid."""
    person, cloth, *_ = data.pair(name, (1024, 768))
    q = cv2.resize(c.numpy(), (768, 1024)) * 2 - .5
    out = cv2.remap(cloth, q[..., 0], q[..., 1], cv2.INTER_LINEAR)
    out[cv2.resize(valid.numpy().astype(np.uint8), (768, 1024), interpolation=0) == 0] = 255
    return np.hstack([person, out])
