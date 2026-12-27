"""SIFT matches between the garment photo and the person wearing it. Points are x, y in 0..1."""
import cv2
import numpy as np

SIZE = (1024, 768)


def sift(person, cloth, region, cmask):
    """BGR images and bool masks at SIZE. Returns person and garment points in pixels at 512x384."""
    s = cv2.SIFT_create(8000, contrastThreshold=.01)
    grey = lambda im: cv2.createCLAHE(2., (8, 8)).apply(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY))
    kp, dp = s.detectAndCompute(grey(person), region.astype(np.uint8) * 255)
    kc, dc = s.detectAndCompute(grey(cloth), cmask.astype(np.uint8) * 255)
    none = np.zeros((0, 2), np.float32)
    if dp is None or dc is None or len(kp) < 2 or len(kc) < 2:
        return none, none
    root = lambda d: np.sqrt(d / (d.sum(1, keepdims=True) + 1e-6)).astype(np.float32)
    one = [m[0] for m in cv2.BFMatcher().knnMatch(root(dp), root(dc), k=2) if len(m) == 2 and m[0].distance < .85 * m[1].distance]
    back = {m.queryIdx: m.trainIdx for m in cv2.BFMatcher().match(root(dc), root(dp))}
    good = [m for m in one if back.get(m.trainIdx) == m.queryIdx]
    turn = lambda m: abs((kp[m.queryIdx].angle - kc[m.trainIdx].angle + 180) % 360 - 180)
    good = [m for m in good if turn(m) < 60 and .4 < kp[m.queryIdx].size / kc[m.trainIdx].size < 2.5]
    if not good:
        return none, none
    return (np.float32([kp[m.queryIdx].pt for m in good]) / 2 + .25, np.float32([kc[m.trainIdx].pt for m in good]) / 2 + .25)


def consistent(p, q, k=6, tol=6.):
    """Keep matches predicted by an affine map through their nearest neighbours (no global model, folds allowed)."""
    keep = np.zeros(len(p), bool)
    if len(p) < k + 1:
        return keep
    d = np.linalg.norm(p[:, None] - p[None], axis=2)
    for i in range(len(p)):
        j = np.argsort(d[i])[1:2 * k + 1]
        a, ok = cv2.estimateAffine2D(p[j], q[j], ransacReprojThreshold=tol)
        if a is not None and ok.sum() >= k // 2 + 1:
            keep[i] = np.linalg.norm(a @ [*p[i], 1] - q[i]) < tol
    return keep


def matches(person, cloth, region, cmask):
    """Consistent matches in 0..1. Empty when there is nothing to match (plain garments)."""
    cv2.setNumThreads(1)
    try:
        p, q = sift(person, cloth, region, cmask)
        k = consistent(p, q)
        return p[k] / np.float32([384, 512]), q[k] / np.float32([384, 512])
    except (cv2.error, ValueError, IndexError):
        return np.zeros((0, 2), np.float32), np.zeros((0, 2), np.float32)
