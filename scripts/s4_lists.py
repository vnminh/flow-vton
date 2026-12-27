"""500 random validation pairs (own garment) and the same people with another garment. The 8 tuning garments are left out."""
import json
import random
import sys
from pathlib import Path

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R))
from flow_vton import data

dev = set(json.loads((R / "results/garments.json").read_text())["dev"])
names = [n for n in data.split()["val"] if n not in dev]
random.Random(1).shuffle(names)
names = names[:500]
(R / "results/paired500.json").write_text(json.dumps(names))
(R / "results/unpaired500.json").write_text(json.dumps([f"{a}+{b}" for a, b in zip(names, names[1:] + names[:1])]))
