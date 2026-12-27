"""Words printed on the other validation garments: read on the garment photo AND legible (>=0.8) on the 1024 px photo of the person.
The second condition removes collar labels, so no hand-drawn boxes are needed. jvton-env + PYTHONPATH=.tools/ocr."""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(R), str(R / "scripts")]


def words(n):
    import s2_score as s
    from flow_vton import data
    person, cloth, region, _ = data.pair(n, (1024, 768))
    ref = [t for _, t, c in s.read(cloth) if c > .8 and len(t) >= 3]
    if not ref or not region.any():
        return n, []
    ys, xs = np.where(region)
    seen = [x[1] for x in s.read(person[ys.min():ys.max() + 1, xs.min():xs.max() + 1])]
    return n, [w for w in ref if s.found(w, seen) >= .8]


if __name__ == "__main__":
    from flow_vton import data
    todo = [n for n in data.split()["val"] if n not in data.groups()]
    with ProcessPoolExecutor(2) as ex:
        out = dict(ex.map(words, todo, chunksize=8))
    out = {n: w for n, w in out.items() if w}
    json.dump(out, open(R / "results/new_words.json", "w"), indent=1)
    print(len(todo), "garments,", len(out), "with legible words")
