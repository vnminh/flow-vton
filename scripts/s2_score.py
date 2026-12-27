"""Score generated images: letters read by OCR and LPIPS inside the garment region, paired differences to O0.

    PYTHONPATH=.tools/ocr jvton-env/python scripts/s2_score.py results/s2 [O1 O2 ...]
OCR score: share of each garment word's letters read in order on the generated person, weighted by word length.
The reference words are read on the garment photo inside the hand-drawn print boxes (boxes.py), as in the earlier E0 test.
"""
import difflib
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

R = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(R), str(R / "scripts")]
from boxes import BOXES
from flow_vton import data

norm, _ocr = lambda s: re.sub(r"[^a-z0-9]", "", s.lower()), None


def up(im, side=1024):
    return cv2.resize(im, None, fx=side / max(im.shape[:2]), fy=side / max(im.shape[:2]), interpolation=cv2.INTER_CUBIC)


def read(im):
    global _ocr
    if _ocr is None:
        from rapidocr_onnxruntime import RapidOCR
        _ocr = RapidOCR(intra_op_num_threads=6)
    r, _ = _ocr(up(im))
    return [(np.mean(x[0], 0) / (1024 / max(im.shape[:2])), norm(x[1]), float(x[2])) for x in r or []]


def reference(name):
    """Words of at least 3 letters read confidently inside the print boxes of the garment photo."""
    new = json.loads((R / "results/new_words.json").read_text())
    if name in new:
        return new[name]
    text = sorted(n for n, g in data.groups().items() if g == "text" and n not in new)
    boxes = BOXES.get(text.index(name)) if name in text else None
    if not boxes:
        return []
    _, cloth, _, m = data.pair(name, (1024, 768))
    ys, xs = np.where(m)
    s = int(max(np.ptp(ys), np.ptp(xs)) * 1.06)
    y0, x0 = (ys.min() + ys.max()) / 2 - s / 2, (xs.min() + xs.max()) / 2 - s / 2
    inside = lambda p: any(a <= (p[0] - x0) * 10 / s <= c and b <= (p[1] - y0) * 10 / s <= d for a, b, c, d in boxes)
    return [t for p, t, c in read(cloth) if c > .8 and len(t) >= 3 and inside(p)]


def found(word, texts):
    best = 0
    for t in texts:
        n = len(word)
        for i in range(max(1, len(t) - n + 1)):
            w = t[max(0, i - 1):i + n + 1]
            same = sum(b.size for b in difflib.SequenceMatcher(None, word, w, False).get_matching_blocks())
            best = max(best, same / max(n, len(w) - 2))
    return best


def legible(im, ref):
    t = [x[1] for x in read(im)]
    t.append("".join(t))
    return float(np.average([found(w, t) for w in ref], weights=[len(w) for w in ref]))


def interval(d):
    d = np.asarray(d)
    return np.percentile(d[np.random.default_rng(0).integers(0, len(d), (10000, len(d)))].mean(1), [2.5, 97.5])


def main():
    import lpips
    net = lpips.LPIPS(net="alex", spatial=True, verbose=False)
    root, groups = R / sys.argv[1], data.groups()
    arms = sys.argv[2:] or sorted(p.name for p in root.iterdir() if p.is_dir() and p.name != "O0")
    rows = {}
    for f in sorted((root / "O0").glob("*.png")):
        n = f.stem
        person, _, region, _ = data.pair(n)
        ref = reference(n)
        box = np.where(cv2.dilate(region.astype(np.uint8), np.ones((9, 9))))
        cut = lambda im: im[box[0].min():box[0].max() + 1, box[1].min():box[1].max() + 1]
        r = rows[n] = {"group": groups.get(n), "ref": ref, "real": {"ocr": legible(cut(person), ref) if ref else None}}
        t = lambda im: torch.from_numpy(im[..., ::-1].copy()).permute(2, 0, 1)[None].float() / 127.5 - 1
        m = torch.from_numpy(region)[None, None].float()
        for arm in ["O0", *arms]:
            im = cv2.imread(str(root / arm / f"{n}.png"))
            if im is None:
                continue
            with torch.no_grad():
                d = net(t(im) * m + t(person) * (1 - m), t(person))
            r[arm] = {"ocr": legible(cut(im), ref) if ref else None, "lpips": float((d * m).sum() / m.sum())}
    (root / "scores.json").write_text(json.dumps(rows, indent=1))
    for arm in arms:
        both = {n: r for n, r in rows.items() if arm in r}
        t = [n for n in both if both[n]["ref"]]
        if t:
            a, b = (np.array([both[n][k]["ocr"] for n in t]) for k in (arm, "O0"))
            print(f"{arm:8s} OCR {a.mean():.3f} vs O0 {b.mean():.3f}, real {np.mean([both[n]['real']['ocr'] for n in t]):.3f}: "
                  f"{(a - b).mean():+.3f} {np.round(interval(a - b), 3)} n={len(t)}")
        for g in ("all", "text", "pattern", "plain"):
            s = [n for n in both if g in ("all", both[n]["group"])]
            if s:
                a, b = (np.array([both[n][k]["lpips"] for n in s]) for k in (arm, "O0"))
                print(f"         LPIPS {g:8s} {a.mean():.4f} vs {b.mean():.4f}: {100 * (a.mean() / b.mean() - 1):+.1f}% "
                      f"{np.round(100 * interval(a - b) / b.mean(), 1)} n={len(s)}, better {int((a < b).sum())}")


if __name__ == "__main__":
    main()
