"""B1 and B4: train the try-on model, alone or together with the warp network. Several GPUs: torchrun --nproc_per_node N.

    train.py --out runs/b1 --weight weights/R0.pt                                       base
    train.py --out runs/b4 --weight runs/b1/weights.pt --warp ... --heads ...           base + warp network, gated attention
OUT/weights.pt: averaged weights, used by every later step. OUT/state.pt: everything needed by --resume. OUT/log.jsonl.
"""
import _path  # noqa: F401
import argparse
import json
import math
import os
import signal
import time
from pathlib import Path

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader

from flow_vton import data
from flow_vton.flow import Regions
from flow_vton.flux import CONDITIONS, VAE, drop_garment, load_flux, load_text
from flow_vton.gate import Controller
from flow_vton.warpnet import load_warp, match_loss


def parse():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--weight", help="starting point: a weights.pt of this script or the LoRA checkpoint R0")
    ap.add_argument("--size", type=data.parse_size, default="1024x768")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=2, help="images per GPU and micro-step")
    ap.add_argument("--accum", type=int, default=8, help="micro-steps per update")
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--final-lr", type=float, default=.1, help="cosine decay to this fraction of --lr")
    ap.add_argument("--weight-decay", type=float, default=.01)
    ap.add_argument("--clip", type=float, default=1.)
    ap.add_argument("--ema", type=float, default=.999, help="averaging per update")
    ap.add_argument("--drop", type=float, default=.1, help="share of samples without garment, needed for guidance")
    ap.add_argument("--t-shift", type=float, help="timestep shift; default sqrt(tokens / 768): 1 at 512x384, 2 at 1024x768")
    ap.add_argument("--no-augment", action="store_true")
    ap.add_argument("--warp", help="B4: warp network, trained along")
    ap.add_argument("--heads", help="B4: heads.pt of steps/probe.py")
    ap.add_argument("--tau", type=float, default=.05, help="B4: softness of the region")
    ap.add_argument("--warp-lr", type=float, default=1e-5)
    ap.add_argument("--match-weight", type=float, default=.1, help="B4: weight of the SIFT loss that keeps the warp network honest")
    ap.add_argument("--matches", default="cache/matches")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--val-every", type=int, default=500)
    ap.add_argument("--val-images", type=int, default=64)
    ap.add_argument("--save-minutes", type=float, default=30)
    ap.add_argument("--keep-every", type=int, default=5000, help="also keep weights_STEP.pt")
    ap.add_argument("--stop-after", type=int, default=0, help="stop after this many updates (speed test), keeping the --steps schedule")
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    if bool(a.warp) != bool(a.heads):
        ap.error("--warp and --heads go together")
    return a


def noise_and_t(seeds, shape, shift, device):
    """One generator per image: independent of batch size and of the variant that is trained."""
    x, t = [], []
    for s in seeds:
        g = torch.Generator().manual_seed(s)
        x.append(torch.randn(shape, generator=g))
        t.append(torch.sigmoid(torch.randn((), generator=g)))
    t = torch.stack(t)
    return torch.stack(x).to(device), (shift * t / (1 + (shift - 1) * t)).to(device)


class Trainer:
    def __init__(self, a):
        self.a, self.rank, self.world = a, int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
        self.device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
        torch.cuda.set_device(self.device)
        if self.world > 1:
            dist.init_process_group("nccl")
        torch.backends.cuda.matmul.allow_tf32 = True
        self.out, self.names = Path(a.out), data.split_names("train")
        self.vae = VAE(self.device, torch.bfloat16)
        self.model = load_flux(a.size, a.weight, train=True, device=self.device)
        self.shift = a.t_shift or math.sqrt(self.model.n / 768)
        self.text = load_text(self.device)
        self.warp = self.control = None
        if a.warp:
            self.warp = load_warp(a.warp, self.device)        # eval mode: no dropout, gradients still flow
            self.control = Controller(torch.load(a.heads, weights_only=True)["heads"])
            self.control.mode = "gate"
            self.model.set_control(self.control)
        if not a.no_compile:
            self.model.compile_blocks()
        self.params = self.model.trainable()
        groups = [{"params": list(self.params.values()), "base": a.lr, "lr": a.lr}]
        if self.warp:
            groups.append({"params": list(self.warp.parameters()), "base": a.warp_lr, "lr": a.warp_lr})
        self.opt, self.step = torch.optim.AdamW(groups, betas=(.9, .999), weight_decay=a.weight_decay, fused=True), 0
        self.ema = {n: p.detach().float().cpu().clone() for n, p in self.params.items()} if self.rank == 0 else {}
        self.weights, self.state = self.out / "weights.pt", self.out / "state.pt"
        if a.resume and self.state.exists():
            s = torch.load(self.state, map_location="cpu", weights_only=False)
            with torch.no_grad():
                for n, p in self.params.items():
                    p.copy_(s["params"][n])
            if self.rank == 0:
                self.ema = s["ema"]
            self.opt.load_state_dict(s["opt"])
            if self.warp:
                self.warp.load_state_dict(s["warp"])
            self.step = s["step"]
        elif self.state.exists():
            raise SystemExit(f"{self.state} exists: pass --resume or another --out")

    def losses(self, batch, seeds, drop=True):
        a, dev = self.a, self.device
        b = len(seeds)
        images = torch.cat([batch["person"], *(batch[k] for k in CONDITIONS)])
        z = torch.cat([self.vae.encode(x) for x in images.split(1)]).unflatten(0, (4, b))
        x0, cond = z[0], z[1:].transpose(0, 1)
        noise, t = noise_and_t(seeds, x0.shape[1:], self.shift, dev)
        if drop and a.drop:
            gone = [torch.rand((), generator=torch.Generator().manual_seed(s + 1)).item() < a.drop for s in seeds]
            cond = drop_garment(cond, torch.tensor(gone, device=dev))
        match = None
        if self.warp:
            self.control.regions = Regions(self.warp, batch["warp"].to(dev), tau=a.tau)
            has = batch["has_matches"].to(dev)
            if has.any():
                match = match_loss(self.control.regions.field[has], batch["pq"].to(dev)[has])
        tt = t[:, None, None]
        with torch.autocast("cuda", torch.bfloat16):
            v = self.model((1 - tt) * x0 + tt * noise, cond, t, self.text)
        return (v.float() - (noise - x0)).square().mean(), match

    def loader(self, names, plan, augment):
        ds = data.TrainSet(names, self.a.size, augment, self.a.matches if self.warp else None)
        return DataLoader(ds, batch_sampler=plan, num_workers=self.a.workers, pin_memory=True)

    @torch.no_grad()
    def validate(self):
        names, total = data.split_names("val")[:self.a.val_images], 0.
        plan = [[(j, (0, 0, j)) for j in range(i, min(i + self.a.batch, len(names)))] for i in range(0, len(names), self.a.batch)]
        for keys, batch in zip(plan, self.loader(names, plan, False)):
            total += self.losses(batch, [10 ** 9 + 2 * j for j, _ in keys], drop=False)[0].item() * len(keys)
        return total / len(names)

    def save(self):
        if self.rank:
            return
        put = lambda obj, path: (torch.save(obj, path.with_suffix(".tmp")), path.with_suffix(".tmp").replace(path))
        w = self.model.checkpoint(self.ema)
        if self.warp:
            w["warp"] = {n: p.detach().cpu().clone() for n, p in self.warp.state_dict().items()}
            w["tau"] = self.a.tau
        w |= {"step": self.step, "size": list(self.a.size)}
        put(w, self.weights)
        if self.step and self.step % self.a.keep_every == 0:
            put(w, self.out / f"weights_{self.step}.pt")
        put({"params": {n: p.detach().cpu() for n, p in self.params.items()}, "ema": self.ema, "opt": self.opt.state_dict(),
             "warp": self.warp and self.warp.state_dict(), "step": self.step}, self.state)

    def log(self, **row):
        if self.rank == 0:
            with open(self.out / "log.jsonl", "a") as f:
                f.write(json.dumps(row) + "\n")
            print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()), flush=True)

    def run(self):
        a, stop = self.a, []
        self.out.mkdir(parents=True, exist_ok=True)
        if self.step == 0:
            if self.rank == 0:
                (self.out / "args.json").write_text(json.dumps(vars(a), indent=1))
            self.log(event="start", trainable=sum(p.numel() for p in self.params.values()), shift=float(self.shift), val=self.validate())
        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, lambda *_: stop.append(1))
        plan = data.Plan(len(self.names), a.batch, a.seed, self.step * a.accum, a.steps * a.accum, self.rank, self.world)
        stream = iter(self.loader(self.names, plan, not a.no_augment))
        saved, clock, since, bad, logs, first = time.time(), time.time(), self.step, 0, {}, self.step
        while self.step < a.steps:
            warm, done = min(1., (self.step + 1) / a.warmup), self.step / a.steps
            for g in self.opt.param_groups:
                g["lr"] = g["base"] * warm * (a.final_lr + (1 - a.final_lr) * (1 + math.cos(math.pi * done)) / 2)
            for m in range(a.accum):
                micro = self.step * a.accum + m
                seeds = [2 * (a.seed * 10 ** 8 + (micro * self.world + self.rank) * a.batch + i) for i in range(a.batch)]
                gen, match = self.losses(next(stream), seeds)
                (gen / a.accum + (a.match_weight * match / a.accum if match is not None else 0)).backward()
                logs.setdefault("loss", []).append(gen.detach())
                if match is not None:
                    logs.setdefault("match", []).append(match.detach())
            groups = [g["params"] for g in self.opt.param_groups]
            for p in (p for g in groups for p in g):
                if self.world > 1:
                    if p.grad is None:
                        p.grad = torch.zeros_like(p)
                    dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)
            norms = [torch.nn.utils.clip_grad_norm_(g, a.clip) for g in groups]
            if all(torch.isfinite(n) for n in norms):
                self.opt.step()
                bad = 0
            else:
                bad += 1
                self.log(step=self.step + 1, event="skipped a non-finite gradient")
                if bad == 10:
                    raise RuntimeError("10 non-finite gradients in a row")
            self.opt.zero_grad(set_to_none=True)
            self.step += 1
            s, end = self.step, self.step == a.steps
            if self.rank == 0 and (s % 10 == 0 or end):     # averaged on the CPU, every 10 updates
                k = min(a.ema ** 10, s / (s + 100)) if a.ema else 0.
                for n, p in self.params.items():
                    self.ema[n].lerp_(p.detach().float().cpu(), 1 - k)
            if s % 20 == 0 or end or s == first + a.stop_after:
                self.log(step=s, **{k: float(torch.stack(v).mean()) for k, v in logs.items()}, lr=self.opt.param_groups[0]["lr"], grad=float(norms[0]),
                         sec_per_step=(time.time() - clock) / (s - since), vram_gb=torch.cuda.max_memory_allocated() / 2 ** 30)
                logs, clock, since = {}, time.time(), s
            if s % a.val_every == 0 or end:
                self.log(step=s, val=self.validate())
                clock, since = time.time(), s
            flag = torch.tensor([bool(stop) or s == first + a.stop_after, time.time() - saved > 60 * a.save_minutes], device=self.device, dtype=torch.int)
            if self.world > 1:
                dist.all_reduce(flag, op=dist.ReduceOp.MAX)
            if end or flag.any() or s % a.keep_every == 0:
                if not a.stop_after:
                    self.save()
                saved, clock, since = time.time(), time.time(), s
                if flag[0] and not end:
                    self.log(step=s, event="stopped, continue with --resume")
                    raise SystemExit(0 if a.stop_after else 143)
        if self.world > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    Trainer(parse()).run()
