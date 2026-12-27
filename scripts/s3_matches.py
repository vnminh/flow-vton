"""Step 3: SIFT matches of the training pairs (never validation), the targets of the warp network. Resumable.

    s3_matches.py [--limit N] [--workers 4]
"""
import argparse
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R))
from flow_vton import data, match

OUT = R / "cache/train_matches"


def one(name):
    f = OUT / f"{name}.npz"
    if not f.exists():
        cv2.setNumThreads(1)
        try:
            p, q = match.sift(*data.pair(name, (1024, 768)))
            k = match.consistent(p, q)
            p, q = p[k], q[k]
        except (cv2.error, ValueError, IndexError):  # nothing to match on a plain garment
            p = q = np.zeros((0, 2))
        np.savez(f, p=np.float32(p), q=np.float32(q))
    return len(np.load(f)["p"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    names, t0 = data.split()["train"][:a.limit], time.time()
    with Pool(a.workers) as pool:
        n = np.array(list(pool.imap_unordered(one, names, chunksize=8)))
    print(f"{len(n)} pairs, {time.time() - t0:.0f} s; >=40 matches: {(n >= 40).sum()}, 0 matches: {(n == 0).sum()}")
