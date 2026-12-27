"""VITON-HD. Splits: train (10,647), val (1,000 pairs cut from the training folder), test (2,032).

An item is "person" (own garment, paired) or "person+garment" (another garment, unpaired).
"""
import os
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

REPO = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("VTON_DATA", REPO.parent / "high-resolution-viton-zalando-dataset"))
CLASSES = (5, 6, 7)          # upper clothes, dress, coat in image-parse-v3
WARP_SIZE = (256, 192)       # input size of the warp network
MATCHES = 128                # matches per training sample


def split_names(split):
    if split == "test":
        return sorted(p.stem for p in (DATA / "test/image").glob("*.jpg"))
    names = sorted(p.stem for p in (DATA / "train/image").glob("*.jpg"))
    random.Random(0).shuffle(names)
    return names[:1000] if split == "val" else names[1000:]


def items(split, setting, limit=0):
    """A fixed random order, so that a larger limit always contains the smaller one."""
    if setting == "paired":
        out = split_names(split)
    elif split == "test":    # the official pairs
        out = ["+".join(x.split(".")[0] for x in line.split()) for line in (DATA / "test_pairs.txt").read_text().splitlines() if line]
    else:
        names = split_names(split)
        out = [f"{a}+{b}" for a, b in zip(names, names[1:] + names[:1])]
    random.Random(1).shuffle(out)
    return out[:limit or None]


def parse_size(text):
    h, w = map(int, text.lower().split("x"))
    if h % 16 or w % 16 or h * 3 != w * 4:
        raise ValueError(f"--size must be HEIGHTxWIDTH, 4:3 and divisible by 16 (e.g. 1024x768), got {text}")
    return h, w


class Files:
    """Reads the images of one split. Colour images are BGR uint8, masks bool."""

    def __init__(self, split):
        self.root = DATA / ("test" if split == "test" else "train")

    def path(self, kind, name):
        if kind == "agnostic-mask":  # the archive writes NAME_mask.png, some copies NAME.png
            p = self.root / kind / f"{name}_mask.png"
            return p if p.exists() else self.root / kind / f"{name}.png"
        return self.root / kind / f"{name}.{'png' if kind.startswith('image-parse') else 'jpg'}"

    def read(self, kind, name, size, grey=False):
        im = cv2.imread(str(self.path(kind, name)), 0 if grey else 1)
        if im is None:
            raise FileNotFoundError(self.path(kind, name))
        return im if im.shape[:2] == tuple(size) else cv2.resize(im, size[::-1], interpolation=cv2.INTER_AREA)

    def person(self, item, size):
        return self.read("image", item.split("+")[0], size)

    def garment(self, item, size):
        return self.read("cloth", item.split("+")[-1], size)

    def garment_mask(self, item, size):
        return self.read("cloth-mask", item.split("+")[-1], size, True) > 127

    def hidden(self, item, size):
        """The area that has to be painted."""
        return self.read("agnostic-mask", item.split("+")[0], size, True) > 127

    def worn(self, item, size):
        """Garment region on the real photo. Only for scoring and matching, never a model input."""
        from PIL import Image
        im = Image.open(self.path("image-parse-v3", item.split("+")[0])).resize(size[::-1], Image.NEAREST)
        return np.isin(np.array(im), CLASSES)

    def inputs(self, item, size):
        p = item.split("+")[0]
        return {"agnostic": self.read("agnostic-v3.2", p, size), "densepose": self.read("image-densepose", p, size),
                "garment": self.garment(item, size), "garment_mask": self.garment_mask(item, size), "hidden": self.hidden(item, size)}


def to_tensor(bgr):
    """BGR uint8 -> RGB (3, H, W) in [-1, 1]."""
    return torch.from_numpy(bgr[..., ::-1].copy()).permute(2, 0, 1).float() / 127.5 - 1


def warp_input(d):
    """(11, 256, 192) uint8: agnostic, DensePose, garment, garment mask, hidden area."""
    small = lambda im: cv2.resize(im, WARP_SIZE[::-1], interpolation=cv2.INTER_AREA)
    mask = lambda m: small(m.astype(np.uint8) * 255)[..., None]
    x = np.concatenate([small(d["agnostic"]), small(d["densepose"]), small(d["garment"]), mask(d["garment_mask"]), mask(d["hidden"])], 2)
    return torch.from_numpy(x).permute(2, 0, 1)


def load_matches(folder, name):
    """Person and garment points in 0..1 (see match.py)."""
    d = np.load(Path(folder) / f"{name}.npz")
    return d["p"], d["q"]


class TrainSet(Dataset):
    """Key (index, seed): the sample and its augmentation depend only on the key, so a run can resume exactly."""

    def __init__(self, names, size, augment=True, matches=None, split="train"):
        self.files, self.names, self.size, self.augment, self.matches = Files(split), names, size, augment, matches

    def __len__(self):
        return len(self.names)

    def __getitem__(self, key):
        i, seed = key
        name, rng, (h, w) = self.names[i], np.random.default_rng(seed), self.size
        d = {"person": self.files.person(name, self.size)} | self.files.inputs(name, self.size)
        p = q = np.zeros((0, 2), np.float32)
        if self.matches and (Path(self.matches) / f"{name}.npz").exists():
            p, q = load_matches(self.matches, name)
        if self.augment and rng.random() < .5:       # mirror person and garment together
            d = {k: v[:, ::-1].copy() for k, v in d.items()}
            p, q = (np.stack([1 - a[:, 0], a[:, 1]], 1) for a in (p, q))
        if self.augment and rng.random() < .5:       # move and scale the person side, as in StableVITON and IDM-VTON
            s, (tx, ty) = 1 + rng.uniform(-.2, .2), rng.uniform(-.2, .2, 2)
            m = np.float32([[s, 0, ((1 - s) / 2 + tx) * w], [0, s, ((1 - s) / 2 + ty) * h]])
            for k in ("person", "agnostic", "densepose", "hidden"):
                im = d[k].astype(np.uint8)
                im = cv2.warpAffine(im, m, (w, h), flags=cv2.INTER_NEAREST if k == "hidden" else cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                d[k] = im > 0 if k == "hidden" else im
            p = (p - .5) * s + .5 + np.float32([tx, ty])
        ok = ((p > 0) & (p < 1)).all(1)
        p, q = p[ok], q[ok]
        out = {k: to_tensor(d[k]) for k in ("person", "agnostic", "densepose", "garment")} | {"warp": warp_input(d)}
        pq = np.zeros((2, MATCHES, 2), np.float32)
        if len(p) >= 15:
            j = rng.choice(len(p), MATCHES, replace=len(p) < MATCHES)
            pq = np.float32(np.stack([p[j], q[j]]))
        return out | {"pq": torch.from_numpy(pq), "has_matches": len(p) >= 15}


class Plan:
    """Micro-batch m is a function of (seed, m) only. With several GPUs, each rank takes its own part of it."""

    def __init__(self, n, batch, seed, start, stop, rank=0, world=1):
        self.n, self.batch, self.seed, self.start, self.stop, self.rank, self.world = n, batch, seed, start, stop, rank, world

    def __len__(self):
        return self.stop - self.start

    def __iter__(self):
        epoch, size = -1, self.batch * self.world
        for m in range(self.start, self.stop):
            keys = []
            for j in range(m * size, (m + 1) * size):
                e, r = divmod(j, self.n)
                if e != epoch:
                    epoch, order = e, np.random.default_rng([self.seed, e]).permutation(self.n)
                keys.append((int(order[r]), (self.seed, 7, j)))
            yield keys[self.rank * self.batch:(self.rank + 1) * self.batch]
