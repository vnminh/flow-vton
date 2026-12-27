"""B2.1: SIFT matches of the training pairs, the targets of the warp network. Resumable, CPU only."""
import _path  # noqa: F401
import argparse
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from flow_vton import data, match

FILES = data.Files("train")


def one(job):
    name, out = job
    f = Path(out) / f"{name}.npz"
    if not f.exists():
        s = match.SIZE
        p, q = match.matches(FILES.person(name, s), FILES.garment(name, s), FILES.worn(name, s), FILES.garment_mask(name, s))
        tmp = f.with_suffix(".tmp.npz")
        np.savez(tmp, p=np.float32(p), q=np.float32(q))
        tmp.replace(f)
    return len(np.load(f)["p"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="cache/matches")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    names = data.split_names("train")[:a.limit or None]
    with Pool(a.workers) as pool:
        n = np.array(list(pool.imap_unordered(one, [(x, a.out) for x in names], chunksize=8)))
    print(f"{len(n)} pairs: {(n >= 15).sum()} usable for the warp network (15 matches or more), {(n == 0).sum()} without any match")
