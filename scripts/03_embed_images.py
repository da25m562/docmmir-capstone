"""Stream the image archive of the official sample ONCE, embed the needed images with CLIP, never store raw images.

The 19 archive parts (~59.6 GB) form ONE gzip stream: they are read in order from part 00. If the run is
interrupted, re-run it: embedded images are skipped (the download restarts at part 00 unless --keep-parts was used).
"""
import argparse
import io

import numpy as np
import pandas as pd
from PIL import Image

from docmmir.core import ART, TMP, ensure_dirs, pick_paths
from docmmir.encoders import ClipEncoder
from docmmir.tar_stream import hf_fetcher, iter_tar_members

ap = argparse.ArgumentParser()
ap.add_argument("--repo", default="Lord-Jim/DocMMIR_sample")
ap.add_argument("--parts", type=int, default=19, help="number of archive parts to read (sample archive has 19)")
ap.add_argument("--keep-parts", action="store_true", help="keep downloaded parts (needs ~60 GB free) so a re-run does not re-download")
ap.add_argument("--max-imgs", type=int, default=8, help="images embedded per document (evenly spaced)")
ap.add_argument("--batch", type=int, default=32)
args = ap.parse_args()
ensure_dirs()

S = pd.read_parquet(ART / "sample_docs.parquet", columns=["images"])
needed = {p for paths in S["images"] for p in pick_paths(paths, args.max_imgs)}
print(f"{len(needed)} images needed for {len(S)} documents", flush=True)

out = ART / "img_emb_sample.npz"
IMG: dict[str, np.ndarray] = {}
if out.exists():
    z = np.load(out)
    IMG = dict(zip(z["names"], z["E"]))
    print(f"resuming with {len(IMG)} cached image embeddings", flush=True)

clip = ClipEncoder()


def save() -> None:
    np.savez(out, names=np.array(list(IMG)), E=np.stack(list(IMG.values())))


names, pils, bad, seen = [], [], 0, 0


def flush() -> None:
    global names, pils
    if pils:
        for n, f in zip(names, clip.image_features(pils)):
            IMG[n] = f.astype("float16")
        names, pils = [], []


fetch = hf_fetcher(args.repo, TMP)
for k, (name, blob) in enumerate(iter_tar_members(fetch, range(args.parts), args.keep_parts)):
    key = name.lstrip("./")
    if k < 5:
        print("archive member:", key, flush=True)          # must look like the 'images' paths in the parquet files
    if key not in needed or key in IMG:
        continue
    try:
        pils.append(Image.open(io.BytesIO(blob)).convert("RGB"))
        names.append(key)
    except Exception:
        bad += 1
        continue
    seen += 1
    if len(pils) == args.batch:
        flush()
    if seen % 5000 == 0:
        flush()
        save()
        print(f"{len(IMG)}/{len(needed)} embedded, {bad} unreadable", flush=True)
flush()
save()
missing = len(needed - IMG.keys())
print(f"finished: embedded {len(IMG)} | needed {len(needed)} | missing {missing} | unreadable {bad}")
if missing > 0.05 * len(needed):
    print("WARNING: >5% of the needed images were not found. Compare the printed archive member names with the "
          "'images' paths in the parquet files (path format mismatch?).")