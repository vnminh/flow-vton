"""Scores without an answer photo (and LPIPS when there is one): method GPh0.3 minus the original model O0.

    s4_score.py results/unpaired500
sift: consistent SIFT matches between the garment photo and the generated person (more = more print detail kept);
dino: DINOv2 similarity of the garment photo and the painted-out area; FID / KID against the 1000 real validation photos.
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

R = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(R), str(R / "scripts")]
from flow_vton import data, match
from s2_score import interval

ROOT, ARMS = R / sys.argv[1], sys.argv[2:] or ["O0", "GPh0.3"]


def parts(name):
    p, g = name.split("+")[0], name.split("+")[-1]
    read = lambda f, flag=1, size=(768, 1024): cv2.resize(cv2.imread(str(data.DATA / f), flag), size, interpolation=cv2.INTER_AREA)
    return p, read(f"cloth/{g}.jpg"), read(f"cloth-mask/{g}.jpg", 0) > 127, read(f"agnostic-mask/{p}_mask.png", 0) > 127


def sift(job):
    arm, name = job
    cv2.setNumThreads(1)
    _, cloth, cmask, hidden = parts(name)
    im = cv2.resize(cv2.imread(str(ROOT / arm / f"{name}.png")), (768, 1024), interpolation=cv2.INTER_CUBIC)
    try:
        return int(match.consistent(*match.sift(im, cloth, hidden, cmask)).sum())
    except (cv2.error, ValueError, IndexError):
        return 0


def crop(im, m):
    y, x = np.where(m)
    out = np.where(m[..., None], im, 255)[y.min():y.max() + 1, x.min():x.max() + 1].astype(np.uint8)
    h, w = out.shape[:2]
    s = max(h, w)
    return cv2.resize(cv2.copyMakeBorder(out, (s - h) // 2, s - h - (s - h) // 2, (s - w) // 2, s - w - (s - w) // 2,
                                         cv2.BORDER_CONSTANT, value=(255, 255, 255)), (224, 224), interpolation=cv2.INTER_AREA)


@torch.no_grad()
def dino(images):
    global _dino
    if "_dino" not in globals():
        from transformers import AutoModel
        _dino = AutoModel.from_pretrained("facebook/dinov2-base").cuda().eval()
    x = torch.from_numpy(np.stack(images)[..., ::-1].copy()).permute(0, 3, 1, 2).cuda().float() / 255
    x = (x - x.new_tensor((.485, .456, .406))[:, None, None]) / x.new_tensor((.229, .224, .225))[:, None, None]
    return torch.cat([torch.nn.functional.normalize(_dino(b).pooler_output, dim=1) for b in x.split(64)])


def show(key, a, b, better):
    d = a - b
    lo, hi = interval(d)
    print(f"{key:14s} {a.mean():.4f} vs {b.mean():.4f}: {100 * d.mean() / b.mean():+.1f}% [{100 * lo / b.mean():+.1f} {100 * hi / b.mean():+.1f}] "
          f"n={len(d)} ({better} is better), improved {(d < 0 if better == 'lower' else d > 0).mean():.0%}")


if __name__ == "__main__":
    names = sorted(set.intersection(*({p.stem for p in (ROOT / a).glob("*.png")} for a in ARMS)))
    paired, res = "+" not in names[0], {}
    with ProcessPoolExecutor(60) as ex:
        n = list(ex.map(sift, [(a, x) for a in ARMS for x in names], chunksize=4))
    res["sift"] = np.array(n, float).reshape(len(ARMS), -1)
    info = [parts(n) for n in names]
    g = dino([crop(c, m) for _, c, m, _ in info])
    big = lambda a, n: cv2.resize(cv2.imread(str(ROOT / a / f"{n}.png")), (768, 1024), interpolation=cv2.INTER_CUBIC)
    res["dino"] = np.stack([(dino([crop(big(a, n), i[3]) for n, i in zip(names, info)]) * g).sum(1).cpu().numpy() for a in ARMS])
    if paired:
        import lpips
        net = lpips.LPIPS(net="alex", spatial=True, verbose=False).cuda()
        t = lambda im: torch.from_numpy(im[..., ::-1].copy()).permute(2, 0, 1)[None].cuda().float() / 127.5 - 1
        out = np.zeros((2, len(ARMS), len(names)))
        for j, n in enumerate(names):
            person, _, region, _ = data.pair(n)
            m, y = torch.from_numpy(region)[None, None].cuda().float(), t(person)
            for i, a in enumerate(ARMS):
                x = t(cv2.imread(str(ROOT / a / f"{n}.png")))
                with torch.no_grad():
                    out[0, i, j] = float((net(x * m + y * (1 - m), y) * m).sum() / m.sum().clamp_min(1))
                    out[1, i, j] = float(net(x, y).mean())
        res["lpips garment"], res["lpips image"] = out
    for k, v in res.items():
        for i in range(1, len(ARMS)):
            print(ARMS[i], end=" ")
            show(k, v[i], v[0], "lower" if "lpips" in k else "higher")
    printed = res["sift"].mean(0) >= 20  # both arms count, so the choice favours neither
    print("garments with print (>=20 matches, mean of the arms):", int(printed.sum()))
    for k, v in res.items():
        for i in range(1, len(ARMS)):
            print(ARMS[i], end=" ")
            show("  " + k, v[i][printed], v[0][printed], "lower" if "lpips" in k else "higher")
    (ROOT / "scores.json").write_text(json.dumps({"names": names, "arms": ARMS} | {k: v.tolist() for k, v in res.items()}))
    import scipy.linalg
    from cleanfid import fid
    root = scipy.linalg.sqrtm
    fid.linalg.sqrtm = lambda a, disp=False: (root(a), 0.)  # newer SciPy dropped the argument
    real = R / f"cache/real_val{data.SCALE if data.SCALE > 1 else ''}"
    if not real.exists():
        real.mkdir()
        for n in data.split()["val"]:
            cv2.imwrite(str(real / f"{n}.png"), data.pair(n)[0])
    for a in ARMS:
        kw = dict(verbose=False, num_workers=8)
        print(f"{a}: FID {fid.compute_fid(str(ROOT / a), str(real), **kw):.3f}, KID x1000 {1000 * fid.compute_kid(str(ROOT / a), str(real), **kw):.3f}")
