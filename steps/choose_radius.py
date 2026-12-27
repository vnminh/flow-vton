"""Pick the region width from the validation scores, and decide whether the gate is worth a run on the test set.

    choose_radius.py --scores runs/idm/val.json --base idm --out runs/idm/choice.json
Only lpips_garment decides. A radius passes when its 95% interval is below 0 on all garments or on the printed ones.
Exit code 0: passed, OUT holds the radius with the lowest mean. 3: unclear, more images could settle it. 4: no improvement.
"""
import _path  # noqa: F401
import argparse
import json
from pathlib import Path

import numpy as np

from evaluate import PRINTED, interval

SMALL = -.01        # a mean change weaker than -1% is not worth more images


def judge(score, printed, base):
    """{arm: {group: [mean, low, high] as a fraction of the base}} and the verdict."""
    table = {}
    for arm, v in score.items():
        if arm != base:
            table[arm] = {}
            for group, use in (("all", np.ones(len(printed), bool)), ("printed", printed)):
                if use.sum() >= 10:
                    d, b = (v - score[base])[use], score[base][use].mean()
                    table[arm][group] = [float(x / b) for x in (d.mean(), *interval(d))]
    passed = [arm for arm, t in table.items() if any(hi < 0 for _, _, hi in t.values()) and t["all"][0] < 0]
    if passed:
        return table, 0, min(passed, key=lambda arm: table[arm]["all"][0])
    hope = any(mean <= SMALL for t in table.values() for mean, _, _ in t.values())
    return table, 3 if hope else 4, min(table, key=lambda arm: table[arm]["all"][0])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scores", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    s = json.loads(Path(a.scores).read_text())
    arms = list(s["arms"])
    if len(s["items"]) < 10:
        raise SystemExit("fewer than 10 images: nothing can be decided")
    table, code, best = judge({n: np.array(s["lpips_garment"][i]) for i, n in enumerate(arms)}, np.array(s["sift"]).mean(0) >= PRINTED, a.base)
    for arm, t in table.items():
        print(f"{arm}: " + "; ".join(f"{g} {100 * m:+.1f}% [{100 * lo:+.1f}, {100 * hi:+.1f}]" for g, (m, lo, hi) in t.items()))
    verdict = {0: "PASSED", 3: "UNCLEAR", 4: "NO IMPROVEMENT"}[code]
    print(f"{verdict}: best {best}, {len(s['items'])} images")
    Path(a.out).write_text(json.dumps({"verdict": verdict, "best": best, "radius": int(best[1:]), "images": len(s["items"]), "lpips_garment": table}, indent=1))
    raise SystemExit(code)
