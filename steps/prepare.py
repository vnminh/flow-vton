"""B0: unpack VITON-HD, download FLUX.2 klein base 4B, encode the prompt. Everything already present is skipped.

    prepare.py --zip /path/zalando-hd-resized.zip
"""
import _path  # noqa: F401
import argparse
import zipfile
from pathlib import Path

import torch

from flow_vton import data, flux

NEED = ("agnostic-v3.2", "agnostic-mask", "image-densepose", "cloth", "cloth-mask", "image", "image-parse-v3")
COUNT = {"train": 11647, "test": 2032}


def unpack(archive):
    with zipfile.ZipFile(archive) as z:
        for m in z.infolist():
            parts = Path(m.filename).parts
            if m.is_dir() or ".." in parts:
                continue
            root = next((s for s in COUNT if s in parts), None)
            rel = Path(*parts[parts.index(root):]) if root else Path(parts[-1])
            if root and (len(rel.parts) != 3 or rel.parts[1] not in NEED) or not root and rel.name != "test_pairs.txt":
                continue
            f = data.DATA / rel
            if not f.exists() or f.stat().st_size != m.file_size:
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_bytes(z.read(m))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", default="")
    ap.add_argument("--flux", type=int, default=1, help="0: only the data")
    a = ap.parse_args()
    if a.zip:
        unpack(a.zip)
    for split, n in COUNT.items():
        for kind in NEED:
            found = sum(1 for p in (data.DATA / split / kind).glob("*") if p.stem.replace("_mask", "").replace("_", "").isdigit())
            if found != n and (split, found) != ("test", n + 1):   # one archive carries an extra test entry
                raise SystemExit(f"{data.DATA / split / kind}: {found} files, expected {n}")
    assert (data.DATA / "test_pairs.txt").exists(), "test_pairs.txt is missing"
    if not a.flux:
        raise SystemExit(print("data", data.DATA))
    prompt = data.REPO / "weights/prompt.pt"
    from huggingface_hub import snapshot_download
    parts = ["transformer/*", "vae/*"] + ([] if prompt.exists() else ["text_encoder/*", "tokenizer/*"])
    if not (flux.FOLDER / "transformer").exists() or not (flux.FOLDER / "vae").exists() or not prompt.exists():
        snapshot_download("black-forest-labs/FLUX.2-klein-base-4B", local_dir=flux.FOLDER, allow_patterns=parts)
    if not prompt.exists():
        torch.save(flux.encode_prompt(), prompt)
    print("data", data.DATA, "- prompt", tuple(torch.load(prompt, weights_only=True).shape))
