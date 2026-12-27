"""view.py out.jpg folder arm1,arm2 name ...: garment | real | each arm."""
import sys
from pathlib import Path
import cv2, numpy as np
R = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R))
from flow_vton import data
arms, rows = sys.argv[3].split(","), []
for n in sys.argv[4:]:
    p, c, *_ = data.pair(n)
    rows.append(np.hstack([c, p, *(cv2.imread(str(R / sys.argv[2] / a / f"{n}.png")) for a in arms)]))
im = np.vstack(rows)
s = min(1, 1900 / im.shape[1])
cv2.imwrite(sys.argv[1], cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), [1, 93])
