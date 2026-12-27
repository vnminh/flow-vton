"""Contact sheet: person | garment warped by the teacher flow. s1_view.py out.jpg name ..."""
import sys
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from flow_vton.teacher import draw, teacher
t = []
for n in sys.argv[2:]:
    c, v = teacher(n)
    im = cv2.resize(draw(n, c, v), (480, 320), interpolation=cv2.INTER_AREA)
    cv2.putText(im, f"{n[:5]} {v.float().sum() / 1e3:.0f}k", (4, 316), 0, .5, (0, 0, 255), 1)
    t.append(im)
t += [np.full_like(t[0], 255)] * (-len(t) % 4)
cv2.imwrite(sys.argv[1], np.vstack([np.hstack(t[i:i + 4]) for i in range(0, len(t), 4)]), [1, 92])
