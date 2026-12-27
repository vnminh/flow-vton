"""Wait until the dataset archive is complete, then unpack only the needed training folders (test/ is left alone)."""
import sys
import time
import zipfile
from pathlib import Path

NEED = ("agnostic-v3.2", "agnostic-mask", "image-densepose", "cloth", "cloth-mask", "image", "image-parse-v3")
src, out = Path(sys.argv[1]), Path(__file__).resolve().parents[2] / "high-resolution-viton-zalando-dataset"
while True:
    try:
        z = zipfile.ZipFile(src)  # fails until the directory at the end of the file has arrived
        break
    except (zipfile.BadZipFile, FileNotFoundError):
        time.sleep(15)
n = 0
for m in z.infolist():
    parts = Path(m.filename).parts
    if m.is_dir() or "train" not in parts or ".." in parts:
        continue
    rel = parts[parts.index("train"):]
    if len(rel) == 3 and rel[1] in NEED:
        f = out.joinpath(*rel)
        if not f.exists() or f.stat().st_size != m.file_size:
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(z.read(m))  # checks the CRC
        n += 1
count = {k: len(list((out / "train" / k).glob("*"))) for k in NEED}
print(n, "files", count)
if set(count.values()) != {11647}:
    sys.exit("unexpected number of files")
