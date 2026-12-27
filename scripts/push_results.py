"""Runs on the rented machine: pushes results to a private Hugging Face dataset while the experiments go on.

    HF token in the file given by HF_TOKEN_FILE.   push_results.py REPO ASSETS.tar.gz [--deadline 0910 (UTC)]
Finished folders go up once as tar files, texts and logs every round; at the deadline unfinished folders go up as they are.
"""
import argparse
import io
import os
import subprocess
import tarfile
import time
from pathlib import Path

from huggingface_hub import HfApi

W = Path("/workspace")
MAIN, ABL = W / "flow-vton/results", W / "try/flow-vton/results"
COPIED = {"O0", "GPh0.3", "Gh0.3"}  # in the 12-step ablations these are copies from eval12

ap = argparse.ArgumentParser()
ap.add_argument("repo")
ap.add_argument("assets")
ap.add_argument("--deadline", default="0910")
a = ap.parse_args()
api = HfApi(token=Path(os.environ["HF_TOKEN_FILE"]).read_text().strip())
api.create_repo(a.repo, repo_type="dataset", private=True, exist_ok=True)
assert api.repo_info(a.repo, repo_type="dataset").private, "the repository must be private"
done = {f for f in api.list_repo_files(a.repo, repo_type="dataset") if f.startswith("images/")}


def put(src, dst):
    for k in range(5):
        try:
            api.upload_file(path_or_fileobj=src, path_in_repo=dst, repo_id=a.repo, repo_type="dataset", commit_message=dst)
            return True
        except Exception as e:  # network trouble: try again, then in the next round
            print(time.strftime("%T"), dst, type(e).__name__, str(e)[:150], flush=True)
            time.sleep(10 * (k + 1))
    return False


def folder(d, dst, skip=()):
    tar = Path("/tmp") / (dst.replace("/", "_"))
    with tarfile.open(tar, "w") as t:
        t.add(d, d.name, filter=lambda i: None if set(Path(i.name).parts) & set(skip) else i)
    ok = put(str(tar), dst)
    tar.unlink()
    return ok


def ready():
    """(folder, name in the repository, arms to leave out, finished)"""
    yield MAIN / "eval12", "images/eval74_main.tar", (), True
    for s in ("unpaired500", "paired500"):
        f = MAIN / f"s4_{s}.txt"
        yield MAIN / s, f"images/{s}.tar", (), f.exists() and f"GPh0.3: FID" in f.read_text()
    for d in sorted(ABL.glob("[AC][0-9]*")):
        f = d / "score.txt"
        text = f.read_text() if f.exists() else ""
        yield d, f"images/{d.name}.tar", () if d.name.startswith(("C1", "C2", "C6")) else COPIED, bool(text.strip()) if d.name.startswith("C6") else "LPIPS pattern" in text


if __name__ == "__main__":
    if not api.file_exists(a.repo, "tai-nguyen.tar.gz", repo_type="dataset"):
        put(a.assets, "tai-nguyen.tar.gz")
    while True:
        late = time.strftime("%H%M", time.gmtime()) >= a.deadline
        texts = [(p, f"scores/{p.name}") for p in MAIN.glob("s*_*.txt")] + [(MAIN / "s3_train.log", "scores/s3_train.log")]
        texts += [(d / "scores.json", f"scores/{d.name}.json") for d in MAIN.iterdir() if (d / "scores.json").exists()]
        texts += [(p, f"scores/{p.parent.name}{p.suffix}") for n in ("score.txt", "scores.json") for p in ABL.glob(f"[AC][0-9]*/{n}")]
        texts += [(p, f"logs/{p.name}") for p in W.glob("*.log")]
        for p, dst in texts:
            key = (dst, p.stat().st_mtime if p.exists() else 0)
            if p.exists() and p.stat().st_size and key not in done and put(str(p), dst):
                done.add(key)
        finished = all_done = all(w in ((W / f).read_text() if (W / f).exists() else "") for f, w in (("abl.log", "ABL_DONE"), ("hires.log", "HIRES_DONE")))
        for d, dst, skip, ok in ready():
            if d.exists() and dst not in done:
                if ok or late or finished:
                    if folder(d, dst, skip):
                        done.add(dst)
                        print(time.strftime("%T"), "pushed", dst, flush=True)
                    else:
                        all_done = False
        note = f"{time.strftime('%F %T', time.gmtime())} UTC\nablations finished: {finished}\n" + "\n".join(sorted(x for x in done if isinstance(x, str)))
        put(io.BytesIO(note.encode()), "STATUS.txt")
        if all_done or (late and not finished):
            put(io.BytesIO((note + "\nALL PUSHED").encode()), "STATUS.txt")
            print("PUSH_DONE", flush=True)
            break
        time.sleep(240)
