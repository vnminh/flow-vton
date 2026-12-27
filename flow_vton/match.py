"""Matches between the garment photo and the person wearing it, in 512x384 pixels."""
import sys

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .data import OLD


def sift(person, cloth, region, cmask):
    """Images and masks at 1024x768. Returns (M, 2) person and garment points at 512x384."""
    s = cv2.SIFT_create(8000, contrastThreshold=.01)
    grey = lambda im: cv2.createCLAHE(2., (8, 8)).apply(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY))
    kp, dp = s.detectAndCompute(grey(person), region.astype(np.uint8) * 255)
    kc, dc = s.detectAndCompute(grey(cloth), cmask.astype(np.uint8) * 255)
    none = np.zeros((0, 2), np.float32)
    if dp is None or dc is None or len(kp) < 2 or len(kc) < 2:
        return none, none
    root = lambda d: np.sqrt(d / (d.sum(1, keepdims=True) + 1e-6)).astype(np.float32)
    one = [m[0] for m in cv2.BFMatcher().knnMatch(root(dp), root(dc), k=2) if len(m) == 2 and m[0].distance < .85 * m[1].distance]
    back = {m.queryIdx: m.trainIdx for m in cv2.BFMatcher().match(root(dc), root(dp))}
    good = [m for m in one if back.get(m.trainIdx) == m.queryIdx]
    turn = lambda m: abs((kp[m.queryIdx].angle - kc[m.trainIdx].angle + 180) % 360 - 180)
    good = [m for m in good if turn(m) < 60 and .4 < kp[m.queryIdx].size / kc[m.trainIdx].size < 2.5]
    if not good:
        return none, none
    p = np.float32([kp[m.queryIdx].pt for m in good]) / 2 + .25
    q = np.float32([kc[m.trainIdx].pt for m in good]) / 2 + .25
    return p, q


def consistent(p, q, k=6, tol=6.):
    """Keep matches predicted by an affine map through their nearest neighbours (no global model, folds allowed)."""
    keep = np.zeros(len(p), bool)
    if len(p) < k + 1:
        return keep
    d = np.linalg.norm(p[:, None] - p[None], axis=2)
    for i in range(len(p)):
        j = np.argsort(d[i])[1:2 * k + 1]
        a, ok = cv2.estimateAffine2D(p[j], q[j], ransacReprojThreshold=tol)
        if a is not None and ok.sum() >= k // 2 + 1:
            keep[i] = np.linalg.norm(a @ [*p[i], 1] - q[i]) < tol
    return keep


class VJEPA:
    MEAN, STD = (.485, .456, .406), (.229, .224, .225)

    def __init__(self, device="cuda"):
        sys.path.insert(0, str(OLD / "third_party/vjepa2"))
        from app.vjepa_2_1.models import vision_transformer as vit
        m = vit.vit_large(patch_size=16, img_size=(384, 384), num_frames=64, tubelet_size=2, use_sdpa=True, use_SiLU=False,
                          wide_SiLU=True, uniform_power=False, use_rope=True, img_temporal_dim_size=1, interpolate_rope=True,
                          n_output_distillation=1)
        s = torch.load(OLD / "weights/vjepa2_1_vitl_dist_vitG_384.pt", map_location="cpu", mmap=True, weights_only=True)["ema_encoder"]
        m.load_state_dict({k.replace("module.", "").replace("backbone.", ""): v for k, v in s.items()})
        self.m, self.device = m.to(device).eval().requires_grad_(False), device

    @torch.no_grad()
    def __call__(self, bgr):
        x = torch.from_numpy(bgr[..., ::-1].copy()).permute(2, 0, 1)[None].to(self.device).float() / 255
        x = (x - x.new_tensor(self.MEAN)[:, None, None]) / x.new_tensor(self.STD)[:, None, None]
        with torch.autocast(self.device, torch.bfloat16):
            return self.m(x.unsqueeze(2))[0].float()


def dense(fp, fc, region, cmask, grid, cell=8., back=1.5):
    """Cycle-consistent nearest neighbours of dense features. cell: token size in 512x384 pixels."""
    pick = lambda m: torch.from_numpy(cv2.resize(m.astype(np.float32), grid[::-1], interpolation=cv2.INTER_AREA) > .5).flatten()
    ip, ic = pick(region).nonzero()[:, 0].to(fp.device), pick(cmask).nonzero()[:, 0].to(fp.device)
    if len(ip) < 8 or len(ic) < 8:
        return np.zeros((0, 2), np.float32), np.zeros((0, 2), np.float32)
    a, b = fp[ip], fc[ic]
    a, b = F.normalize(a - a.mean(0), dim=1), F.normalize(b - b.mean(0), dim=1)
    sim = a @ b.T
    to = sim.argmax(1)
    ret = sim.argmax(0)[to]
    xy = lambda i: torch.stack([i % grid[1], i // grid[1]], 1).float()
    ok = (xy(ip[ret]) - xy(ip)).norm(dim=1) <= back
    px = lambda i: ((xy(i) + .5) * cell).cpu().numpy()
    return px(ip[ok]), px(ic[to[ok]])
