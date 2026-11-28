"""Download ONLY the parquet metadata/text files (about 0.5 GB). Images are streamed later by 03_embed_images.py."""
import argparse

from huggingface_hub import snapshot_download

from docmmir.core import DATA, ensure_dirs

ap = argparse.ArgumentParser()
ap.add_argument("--skip-sample", action="store_true", help="download only the official-split parquet files")
ap.add_argument("--skip-main", action="store_true", help="download only the official sample (enough for the Docker bundle)")
args = ap.parse_args()

ensure_dirs()
if not args.skip_main:
    snapshot_download("Lord-Jim/DocMMIR", repo_type="dataset", local_dir=str(DATA / "main"),
                      allow_patterns=["train/*/*.parquet", "valid/*/*.parquet", "test/*/*.parquet"])
if not args.skip_sample:
    snapshot_download("Lord-Jim/DocMMIR_sample", repo_type="dataset", local_dir=str(DATA / "sample"),
                      allow_patterns=["*.parquet"])
print("done ->", DATA)