"""What steps/generate.py and steps/baselines.py share. Must not import FLUX: the comparison models use an older diffusers."""
import json
import zlib
from pathlib import Path

import cv2
import torch

from . import data
from .flow import Regions
from .gate import Controller
from .warpnet import load_warp


def arguments(ap):
    ap.add_argument("--split", choices=["val", "test"], default="test")
    ap.add_argument("--setting", choices=["paired", "unpaired"], default="paired")
    ap.add_argument("--limit", type=int, default=0, help="0: all pairs")
    ap.add_argument("--size", type=data.parse_size, default="1024x768")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shard", default="0/1", help="i/n: this process makes every n-th image, starting at i")
    ap.add_argument("--warp")
    ap.add_argument("--heads")
    ap.add_argument("--radius", type=int, default=0)
    ap.add_argument("--out", required=True)


def todo(a):
    """Items still to make. A folder only ever holds images of one setting: anything else is an error, not a silent mix."""
    i, n = map(int, a.shard.split("/"))
    out, stamp = Path(a.out), {k: v for k, v in vars(a).items() if k not in ("out", "limit", "batch", "shard", "probe", "holdout", "matches", "share", "images")}
    out.mkdir(parents=True, exist_ok=True)
    for k in ("weight", "warp", "heads"):
        if stamp.get(k):
            stamp[k] = [stamp[k], Path(stamp[k]).stat().st_mtime_ns]
    stamp, f = json.loads(json.dumps(stamp)), out / "settings.json"
    if not f.exists():
        f.write_text(json.dumps(stamp, indent=1))
    elif json.loads(f.read_text()) != stamp:
        raise SystemExit(f"{out} holds images made with other settings or weights (see settings.json there): use another --out")
    return [x for x in data.items(a.split, a.setting, a.limit)[i::n] if not (out / f"{x}.png").exists()]


def controller(a):
    """(controller or None, function that points it at a batch of loaded inputs)"""
    if bool(a.warp) != bool(a.heads):
        raise SystemExit("--warp and --heads go together")
    if not a.warp:
        return None, lambda batch: None
    warp, c = load_warp(a.warp), Controller(torch.load(a.heads, weights_only=True)["heads"])
    tau = torch.load(a.warp, map_location="cpu", weights_only=True).get("tau", 0.)     # set only by step B4
    c.mode = "gate"

    def aim(batch):
        with torch.no_grad():
            c.regions = Regions(warp, torch.stack([data.warp_input(d) for d in batch]).cuda(), tau, a.radius)
    return c, aim


def save(path, bgr):
    tmp = path.with_suffix(".tmp.png")
    cv2.imwrite(str(tmp), bgr)
    tmp.replace(path)


def noise_seed(item, seed):
    return zlib.crc32(f"{item}/{seed}".encode())
