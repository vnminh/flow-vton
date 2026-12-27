"""Score one or more folders of generated images of the same items and write a table.

    evaluate.py --setting paired --arm "R0=runs/b3/base" --arm "R0 + gate=runs/b3/gate" --out runs/b3/paired
The first arm is the reference of the differences (95% bootstrap intervals over garments). Only items present in all arms count.
lpips: AlexNet, whole image. lpips_sq: SqueezeNet, as in CatVTON's eval.py. lpips_garment: AlexNet, garment region only.
sift: consistent matches between garment photo and result. dino: DINOv2 similarity of the garment photo and the painted area.
fid, kid (x1000): CleanFID against the real photos of the split.
"""
import _path  # noqa: F401
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

from flow_vton import data, match

SIZE = (1024, 768)
LOWER = ("lpips", "lpips_sq", "lpips_garment", "fid", "kid")
PRINTED = 20        # SIFT matches


def load(folder, item):
    im = cv2.imread(str(Path(folder) / f"{item}.png"))
    return im if im.shape[:2] == SIZE else cv2.resize(im, SIZE[::-1], interpolation=cv2.INTER_CUBIC)


def count(job):
    folder, item, split = job
    f = data.Files(split)
    return len(match.matches(load(folder, item), f.garment(item, SIZE), f.hidden(item, SIZE), f.garment_mask(item, SIZE))[0])


def crop(im, m):
    y, x = np.where(m)
    if not len(y):
        return np.full((224, 224, 3), 255, np.uint8)
    out = np.where(m[..., None], im, 255)[y.min():y.max() + 1, x.min():x.max() + 1].astype(np.uint8)
    h, w = out.shape[:2]
    s = max(h, w)
    pad = ((s - h) // 2, s - h - (s - h) // 2, (s - w) // 2, s - w - (s - w) // 2)
    return cv2.resize(cv2.copyMakeBorder(out, *pad, cv2.BORDER_CONSTANT, value=(255,) * 3), (224, 224), interpolation=cv2.INTER_AREA)


class Networks:
    def __init__(self, paired):
        from transformers import AutoModel
        self.dino = AutoModel.from_pretrained("facebook/dinov2-base").cuda().eval()
        if paired:
            import lpips
            self.alex, self.squeeze = lpips.LPIPS(net="alex", spatial=True, verbose=False).cuda(), lpips.LPIPS(net="squeeze", verbose=False).cuda()

    def look(self, im):
        x = torch.from_numpy(im[..., ::-1].copy()).permute(2, 0, 1)[None].cuda().float() / 255
        x = (x - x.new_tensor((.485, .456, .406))[:, None, None]) / x.new_tensor((.229, .224, .225))[:, None, None]
        return torch.nn.functional.normalize(self.dino(x).pooler_output[0], dim=0)


@torch.no_grad()
def per_image(net, files, item, folders, paired):
    """{metric: value per arm}"""
    from torchmetrics.functional.image import structural_similarity_index_measure as ssim
    images, hidden = [load(f, item) for f in folders], files.hidden(item, SIZE)
    g = net.look(crop(files.garment(item, SIZE), files.garment_mask(item, SIZE)))
    out = {"dino": [float(net.look(crop(im, hidden)) @ g) for im in images]}
    if paired:
        y, m = data.to_tensor(files.person(item, SIZE))[None].cuda(), torch.from_numpy(files.worn(item, SIZE))[None, None].cuda().float()
        for im in images:
            x = data.to_tensor(im)[None].cuda()
            for k, v in (("ssim", ssim(x / 2 + .5, y / 2 + .5, data_range=1.)), ("lpips", net.alex(x, y).mean()), ("lpips_sq", net.squeeze(x, y).mean()),
                         ("lpips_garment", (net.alex(x * m + y * (1 - m), y) * m).sum() / m.sum().clamp_min(1))):
                out.setdefault(k, []).append(float(v))
    return out


def real_photos(split):
    """The original photos (1024x768) of the split, as links."""
    out = data.REPO / f"cache/real_{split}"
    out.mkdir(parents=True, exist_ok=True)
    for n in data.split_names(split):
        if not (out / f"{n}.jpg").exists():
            (out / f"{n}.jpg").symlink_to(data.Files(split).path("image", n).resolve())
    return out


def features(folder):
    from cleanfid import fid
    return fid.get_folder_features(str(folder), fid.build_feature_extractor("clean", "cuda"), num_workers=8, device=torch.device("cuda"), mode="clean", verbose=False)


def distribution(folder, names, split, work):
    """FID and KID of exactly these items, at the common size. The features of the real photos are computed once and kept."""
    import shutil
    import scipy.linalg
    from cleanfid import fid
    if not getattr(fid, "patched", False):
        root = scipy.linalg.sqrtm
        fid.linalg.sqrtm, fid.patched = lambda a, disp=False: (root(a), 0.), True     # newer SciPy dropped the argument
    kept = data.REPO / f"cache/real_{split}.npy"
    if not kept.exists():
        np.save(kept, features(real_photos(split)))
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    for n in names:
        cv2.imwrite(str(work / f"{n}.png"), load(folder, n))
    x, y = features(work), np.load(kept)
    shutil.rmtree(work)
    np.random.seed(0)
    moments = lambda f: (f.mean(0), np.cov(f, rowvar=False))
    return [float(fid.frechet_distance(*moments(x), *moments(y))), 1000 * float(fid.kernel_distance(x, y))]


def interval(d):
    r = np.random.default_rng(0)
    return np.quantile(d[r.integers(0, len(d), (5000, len(d)))].mean(1), (.025, .975))


def change(new, old, lower):
    d, base = new - old, abs(old.mean())
    if base == 0:
        return "n/a"
    lo, hi = interval(d)
    return f"{100 * d.mean() / base:+.1f}% [{100 * lo / base:+.1f}, {100 * hi / base:+.1f}], {((d < 0) if lower else (d > 0)).mean():.0%}"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", action="append", required=True, help="NAME=FOLDER, the first one is the reference")
    ap.add_argument("--split", choices=["val", "test"], default="test")
    ap.add_argument("--setting", choices=["paired", "unpaired"], required=True)
    ap.add_argument("--against", action="append", default=[], help="NAME of another arm to compare with; may be repeated")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", required=True, help="writes OUT.md and OUT.json")
    a = ap.parse_args()
    arms, files, out, paired = dict(x.split("=", 1) for x in a.arm), data.Files(a.split), Path(a.out), a.setting == "paired"
    items = sorted(set.intersection(*({p.stem for p in Path(f).glob("*.png")} for f in arms.values())))
    known = set(data.items(a.split, a.setting))
    if not items or not set(items) <= known:
        raise SystemExit(f"{len(items)} common images; they must all belong to --split {a.split} --setting {a.setting}")
    print(f"{len(items)} items, arms: {', '.join(arms)}", flush=True)
    with ProcessPoolExecutor(a.workers) as ex:
        n = list(ex.map(count, [(f, x, a.split) for f in arms.values() for x in items], chunksize=4))
    score = {"sift": np.array(n, float).reshape(len(arms), -1)}
    net = Networks(paired)
    rows = [per_image(net, files, x, arms.values(), paired) for x in items]
    score |= {k: np.array([r[k] for r in rows]).T for k in rows[0]}
    dist = [distribution(f, items, a.split, out.parent / f".fid_{out.name}") if len(items) > 1 else [float("nan")] * 2 for f in arms.values()]
    keys = [k for k in ("ssim", "lpips", "lpips_sq", "lpips_garment", "sift", "dino") if k in score]
    arrow = lambda k: "↓" if k in LOWER else "↑"
    lines = [f"# {a.split}, {a.setting}, {len(items)} images at {SIZE[0]}x{SIZE[1]}", "",
             "| | " + " | ".join(f"{k} {arrow(k)}" for k in ["fid", "kid"] + keys) + " |", "| --- " * (len(keys) + 3) + "|"]
    for i, name in enumerate(arms):
        lines.append(f"| {name} | {dist[i][0]:.2f} | {dist[i][1]:.2f} | " + " | ".join(f"{score[k][i].mean():.4f}" for k in keys) + " |")
    names, printed = list(arms), score["sift"].mean(0) >= PRINTED
    for ref in dict.fromkeys(names[:1] + a.against):
        if len(arms) == 1:
            break
        lines += ["", f"Change against **{ref}** (95% interval; share of images that improve):", "",
                  "| | " + " | ".join(f"{k} {arrow(k)}" for k in keys) + " |", "| --- " * (len(keys) + 1) + "|"]
        for name in names:
            for label, use in (("", printed | True), (f", {printed.sum()} printed garments", printed)):
                if name != ref and use.sum() > (0 if not label else 1):
                    cells = [change(score[k][names.index(name)][use], score[k][names.index(ref)][use], k in LOWER) for k in keys]
                    lines.append(f"| {name}{label} | " + " | ".join(cells) + " |")
    lines += ["", f"Printed garments: at least {PRINTED} SIFT matches, averaged over the rows of the table."]
    if len(items) < 1000:
        lines += ["", "FID and KID on fewer than 1000 images are biased: compare them only within this table."]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".md").write_text("\n".join(lines) + "\n")
    out.with_suffix(".json").write_text(json.dumps({"items": items, "arms": arms, "fid_kid": dist} | {k: v.tolist() for k, v in score.items()}))
    print("\n".join(lines))
