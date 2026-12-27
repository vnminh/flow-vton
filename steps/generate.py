"""Generate try-on images with our model, with or without gated attention. Existing images are skipped.

    generate.py --weight W --out DIR --setting paired [--warp WARP --heads HEADS]
--warp and --heads switch the gate on. The same item gets the same noise in every run with the same --seed.
"""
import _path  # noqa: F401
import argparse
import time
from pathlib import Path

import torch

from flow_vton import data
from flow_vton.cli import arguments, controller, noise_seed, save, todo
from flow_vton.flux import CONDITIONS, VAE, load_flux, load_text


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weight", required=True)
    ap.add_argument("--steps", type=int, default=28)
    ap.add_argument("--cfg", type=float, default=1.)
    arguments(ap)
    a = ap.parse_args()
    names, files = todo(a), data.Files(a.split)
    if not names:
        return print("nothing to do")
    control, aim = controller(a)
    vae, model, text = VAE(), load_flux(a.size, a.weight).eval(), load_text()
    model.set_control(control)
    for k in range(0, len(names), a.batch):
        t0, part = time.time(), names[k:k + a.batch]
        batch = [files.inputs(x, a.size) for x in part]
        cond = torch.stack([vae.encode(torch.stack([data.to_tensor(d[c]) for c in CONDITIONS])) for d in batch])
        aim(batch)
        z = model.generate(cond, text, [noise_seed(x, a.seed) for x in part], a.steps, a.cfg)
        for x, zi in zip(part, z):
            im = ((vae.decode(zi[None], model.grid)[0] + 1) * 127.5).round().byte().permute(1, 2, 0).cpu().numpy()
            save(Path(a.out) / f"{x}.png", im[..., ::-1])
        print(f"{k + len(part)}/{len(names)}, {(time.time() - t0) / len(part):.1f} s/image, {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB", flush=True)


if __name__ == "__main__":
    main()
