"""Choose the heads to gate: those that already look at the right place on the garment. Uses held-out training pairs only.

    probe.py --weight W --holdout runs/b2/holdout.json --out runs/b3/heads.pt
OUT: {"heads": {layer: head indices}, "table": {layer: share per head}}.
"""
import _path  # noqa: F401
import argparse
import json
from pathlib import Path

import torch

from flow_vton import data
from flow_vton.gate import Controller


def pairs(holdout, folder, n):
    """Held-out garments with at least 40 matches, and those matches."""
    out = []
    for x in json.loads(Path(holdout).read_text()):
        p, q = data.load_matches(folder, x)
        if len(p) >= 40:
            out.append((x, torch.stack([torch.from_numpy(p), torch.from_numpy(q)], 1).float()))
    return out[:n]


def finish(control, share, out):
    heads = control.choose(share)
    total, picked = sum(len(t) for t in control.table.values()), sum(len(h) for h in heads.values())
    if not picked:
        best = max(float(t.max()) for t in control.table.values())
        raise SystemExit(f"no head reaches --share {share} (best {best:.2f}): the gate has nothing to act on")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"heads": {n: h.cpu() for n, h in heads.items()}, "table": control.table, "share": share}, out)
    print(f"{picked} of {total} heads in {len(heads)} layers: " + ", ".join(f"{n} ({len(h)})" for n, h in heads.items()))


def main():
    from flow_vton.flux import CONDITIONS, VAE, load_flux, load_text
    ap = argparse.ArgumentParser()
    ap.add_argument("--weight", required=True)
    ap.add_argument("--holdout", required=True)
    ap.add_argument("--matches", default="cache/matches")
    ap.add_argument("--share", type=float, default=.3)
    ap.add_argument("--images", type=int, default=16)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--size", type=data.parse_size, default="1024x768")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    files, control = data.Files("train"), Controller()
    control.mode = "probe"
    vae, model, text = VAE(), load_flux(a.size, a.weight).eval(), load_text()
    model.set_control(control, every=True)
    for i, (x, pts) in enumerate(pairs(a.holdout, a.matches, a.images)):
        d = files.inputs(x, a.size)
        control.points = [pts]
        model.generate(vae.encode(torch.stack([data.to_tensor(d[c]) for c in CONDITIONS]))[None], text, [i], a.steps)
    finish(control, a.share, a.out)


if __name__ == "__main__":
    main()
