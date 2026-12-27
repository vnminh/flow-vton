"""Step 1b: fix the evaluation garments before any image is generated. Rule: >=30 SIFT matches, hidden-cell median error <=4 px."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

R = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(R), str(R / "scripts")]
from flow_vton import data
from flow_vton.teacher import LAM, WJ
from s1_matches import OUT, fit

groups, rng, rows = data.groups(), np.random.default_rng(1), {}
for n, g in groups.items():
    d = np.load(OUT / f"{n}.npz")
    sp, sq = d["sp"], d["sq"]
    if len(sp) < 30:
        continue
    cell = (sp // 32).astype(int) @ [100, 1]
    ids = np.unique(cell)
    hide = np.isin(cell, rng.permutation(ids)[:max(1, len(ids) // 5)])
    f, _ = fit(sp[~hide], sq[~hide], d["jp"], d["jq"], WJ, LAM)
    e = np.linalg.norm(f(torch.from_numpy(sp[hide]).cuda()).cpu().numpy() - sq[hide], axis=1)
    rows[n] = {"group": g, "matches": len(sp), "error": float(np.median(e))}
json.dump(rows, open(R / "results/s1_select.json", "w"), indent=1)
for g in ("text", "pattern", "plain"):
    r = [v["error"] for v in rows.values() if v["group"] == g]
    print(f"{g:8s} {len(r)}/{sum(v == g for v in groups.values())} with enough matches, {sum(e <= 4 for e in r)} pass, median error {np.median(r):.2f} px")
