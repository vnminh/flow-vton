"""Contact sheet: garment, real photo, then one column per arm.   view.py --out sheet.jpg --arm A=DIR --arm B=DIR [--items X Y | --count 8]"""
import _path  # noqa: F401
import argparse
from pathlib import Path

import cv2
import numpy as np

from flow_vton import data

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm", action="append", required=True)
    ap.add_argument("--items", nargs="*")
    ap.add_argument("--count", type=int, default=8)
    ap.add_argument("--split", choices=["val", "test"], default="test")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    arms, files, size = dict(x.split("=", 1) for x in a.arm), data.Files(a.split), (512, 384)
    items = a.items or sorted(set.intersection(*({p.stem for p in Path(f).glob("*.png")} for f in arms.values())))[:a.count]
    rows = [np.hstack([files.garment(x, size), files.person(x, size)] +
                      [cv2.resize(cv2.imread(f"{f}/{x}.png"), size[::-1], interpolation=cv2.INTER_AREA) for f in arms.values()]) for x in items]
    head = np.full((40, rows[0].shape[1], 3), 255, np.uint8)
    for i, t in enumerate(["garment", "photo", *arms]):
        cv2.putText(head, t[:24], (i * 384 + 8, 28), 0, .7, (0, 0, 0), 2)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(a.out, np.vstack([head, *rows]))
