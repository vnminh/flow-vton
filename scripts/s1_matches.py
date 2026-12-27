"""Step 1a: matches for every evaluation garment (SIFT + V-JEPA), cached. Then held-out error of the fitted warp.

Whole 32 px cells of SIFT matches are hidden, so the nearest visible match is not right next to the hidden one.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R))
from flow_vton import data, match, warp

OUT = R / "cache/matches"


def collect():
    OUT.mkdir(parents=True, exist_ok=True)
    enc = None
    for n, g in data.groups().items():
        f = OUT / f"{n}.npz"
        if f.exists():
            continue
        enc = enc or match.VJEPA()
        big = data.pair(n, (1024, 768))
        p, q = match.sift(*big)
        k = match.consistent(p, q)
        jp, jq = match.dense(enc(big[0]), enc(big[1]), big[2], big[3], (64, 48))
        np.savez(f, sp=p[k], sq=q[k], raw=len(p), jp=jp, jq=jq)


def fit(sp, sq, jp, jq, wj, lam, cells=(16, 12)):
    t = lambda a: torch.from_numpy(np.asarray(a, np.float32)).cuda()
    p, q = np.concatenate([sp, jp]), np.concatenate([sq, jq])
    w = np.r_[np.ones(len(sp)), np.full(len(jp), wj)]
    return warp.fit(t(p), t(q), t(w), (data.H, data.W), cells, lam)


if __name__ == "__main__":
    collect()
    groups, rng = data.groups(), np.random.default_rng(0)
    names = [n for n in groups if len(np.load(OUT / f"{n}.npz")["sp"]) >= 40]
    print({g: (sum(groups[n] == g for n in names), sum(v == g for v in groups.values())) for g in ("text", "pattern", "plain")}, "garments with >=40 SIFT matches")
    names = [n for g in ("text", "pattern", "plain") for n in [m for m in names if groups[m] == g][:12]]
    rows = {}
    for n in names:
        d = np.load(OUT / f"{n}.npz")
        sp, sq = d["sp"], d["sq"]
        cell = (sp // 32).astype(int) @ [100, 1]
        ids = np.unique(cell)
        hide = np.isin(cell, rng.permutation(ids)[:max(1, len(ids) // 5)])
        if hide.all() or (~hide).sum() < 20:
            continue
        x, y = torch.from_numpy(sp[hide]).cuda(), sq[hide]
        for key, a in {f"both wj={wj} lam={lam}": (sp[~hide], sq[~hide], d["jp"], d["jq"], wj, lam)
                       for wj in (.01, .03) for lam in (.001, .003, .01)}.items():
            e = np.linalg.norm(fit(*a)[0](x).cpu().numpy() - y, axis=1)
            rows.setdefault(key, {})[n] = [float(np.median(e)), float(np.percentile(e, 90))]
        z = np.zeros((0, 2))
        for key, a in {"sift only lam=.1": (sp[~hide], sq[~hide], z, z, 1, .1), "vjepa only lam=1": (z, z, d["jp"], d["jq"], 1., 1.)}.items():
            e = np.linalg.norm(fit(*a)[0](x).cpu().numpy() - y, axis=1)
            rows.setdefault(key, {})[n] = [float(np.median(e)), float(np.percentile(e, 90))]
    json.dump(rows, open(R / "results/s1_heldout_fine.json", "w"))
    for k, v in rows.items():
        print(f"{k:24s}", *(f"{g} {np.mean([v[n][0] for n in v if groups[n] == g]):5.2f}/{np.mean([v[n][1] for n in v if groups[n] == g]):6.2f}"
                            for g in ("text", "pattern", "plain")), "(median / p90 px)")
