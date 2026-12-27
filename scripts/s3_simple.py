"""Step 3 baseline: warp guessed from pose keypoints and the garment mask only (never the answer photo).

Person frame: neck, shoulders, hips. Garment frame: mask box, torso width. A small ridge regression maps one frame to the
other; it is fitted on the other garments only (leave one garment out). Errors are measured at SIFT matches, in px at 512x384.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R))
from flow_vton import data


def person_frame(name):
    f = json.loads((data.DATA / f"openpose_json/{name}_keypoints.json").read_text())["people"]
    if not f:
        return None
    k = np.array(f[0]["pose_keypoints_2d"], float).reshape(-1, 3)
    if (k[[1, 2, 5, 9, 12], 2] <= 0).any():
        return None
    k = k[:, :2] / 2
    y = (k[9] + k[12]) / 2 - k[1]
    return k[1], np.stack([k[5] - k[2], y], 1), k


def garment_frame(name):
    m = cv2.resize(cv2.imread(str(data.DATA / f"cloth-mask/{name}.jpg"), 0), (data.W, data.H), interpolation=cv2.INTER_AREA) > 127
    ys, xs = np.where(m)
    y0, y1 = ys.min(), ys.max()
    rows = [np.where(m[int(y0 + (y1 - y0) * t)])[0] for t in np.linspace(.05, .95, 10)]
    spread = [np.ptp(r) if len(r) else 0 for r in rows]
    size = np.array([np.ptp(xs), y1 - y0], float)
    return np.array([(xs.min() + xs.max()) / 2, y0]), size, np.r_[size[0] / size[1], np.array(spread) / size[0]]


def design(u, extra):
    b = np.c_[np.ones(len(u)), u, u[:, 0] ** 2, u[:, 0] * u[:, 1], u[:, 1] ** 2]
    e = np.r_[1, extra]
    return (b[:, :3, None] * e).reshape(len(u), -1), b[:, 3:]


def prepare(name):
    d = np.load(R / f"cache/matches/{name}.npz")
    p, q = d["sp"], d["sq"]
    f = person_frame(name)
    if f is None or len(p) < 40:
        return None
    o, a, k = f
    go, gs, shape = garment_frame(name)
    u = np.linalg.solve(a, (p - o).T).T
    arms = np.r_[np.linalg.norm(a[:, 0]) / np.linalg.norm(a[:, 1])]
    return dict(p=p, q=q, x=np.hstack(design(u, np.r_[shape, arms])), y=(q - go) / gs, go=go, gs=gs)


def main():
    g = data.groups()
    rows = {n: r for n in g if (R / f"cache/matches/{n}.npz").exists() and (r := prepare(n))}
    names = list(rows)
    print(len(names), "garments")
    for lam in (.01, .1, 1.):
        X = {n: rows[n]["x"].T @ rows[n]["x"] / len(rows[n]["x"]) for n in names}
        Y = {n: rows[n]["x"].T @ rows[n]["y"] / len(rows[n]["x"]) for n in names}
        sx, sy = sum(X.values()), sum(Y.values())
        out = {}
        for n in names:
            r = rows[n]
            w = np.linalg.solve(sx - X[n] + lam * np.eye(len(sx)), sy - Y[n])
            e = np.linalg.norm((r["x"] @ w) * r["gs"] + r["go"] - r["q"], axis=1)
            out[n] = [float(np.median(e)), float(np.percentile(e, 90)), float((e < 16).mean())]
        for grp in ("text", "pattern", "plain"):
            v = np.array([out[n] for n in names if g[n] == grp])
            print(f"lam {lam:4}: {grp:8s} n={len(v):3d} median error {np.median(v[:, 0]):5.1f} px, p90 {np.median(v[:, 1]):5.1f} px, "
                  f"garments with median <=16 px {(v[:, 0] <= 16).mean():.0%}, <=8 px {(v[:, 0] <= 8).mean():.0%}")
    ref = []
    for n in names:
        p, q = rows[n]["p"], rows[n]["q"]
        b = np.c_[p, np.ones(len(p))]
        ref.append(np.median(np.linalg.norm(b @ np.linalg.lstsq(b, q, rcond=None)[0] - q, axis=1)))
    print("best affine fitted on the answer:", round(float(np.median(ref)), 1), "px")


if __name__ == "__main__":
    main()
