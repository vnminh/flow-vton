"""VITON-HD train pairs at 512x384. Only train/ is read; the test split is never touched."""
import csv
import json
import os
import random
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "high-resolution-viton-zalando-dataset/train"
OLD = ROOT / "Jepa-VTON"
SCALE = int(os.environ.get("VTON_SCALE", 1))  # 2: 1024x768, only for arms that do not need the teacher flow
H, W = 512 * SCALE, 384 * SCALE
CLASSES = (5, 6, 7)  # upper clothes, dress, coat in image-parse-v3


def split():
    names = sorted(p.stem for p in (DATA / "image").glob("*.jpg"))
    random.Random(0).shuffle(names)
    return {"val": names[:1000], "train": names[1000:]}


def groups():
    """The 304 garments labelled by hand, plus the other validation garments with legible words (scripts/s1_words.py)."""
    out = {r["name"]: r["group"] for r in csv.DictReader(open(OLD / "report/first-trial/data/groups.csv"))}
    extra = ROOT / "flow-vton/results/new_words.json"
    return out | (dict.fromkeys(json.loads(extra.read_text()), "text") if extra.exists() else {})


def pair(name, size=(H, W)):
    """person and garment BGR images, garment region on the person, garment mask."""
    wh = size[::-1]
    read = lambda f, how=cv2.INTER_AREA, flag=1: cv2.resize(cv2.imread(str(DATA / f), flag), wh, interpolation=how)
    from PIL import Image
    parse = np.array(Image.open(DATA / f"image-parse-v3/{name}.png").resize(wh, Image.NEAREST))
    return (read(f"image/{name}.jpg"), read(f"cloth/{name}.jpg"), np.isin(parse, CLASSES),
            read(f"cloth-mask/{name}.jpg", cv2.INTER_AREA, 0) > 127)
