"""Fallback bundle: frozen MiniLM text-only vectors (no images, no training). Needs only `02_embed_text.py --source sample`."""
import argparse

import numpy as np
import pandas as pd

from docmmir.core import ART
from docmmir.encoders import get_text_arrays
from docmmir.serve import save_bundle

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="bundle")
args = ap.parse_args()

S = pd.read_parquet(ART / "sample_docs.parquet", columns=["id", "title", "domain"])
T, _ = get_text_arrays(S, "sample")
save_bundle(args.out, T, S["id"], S["title"], S["domain"], np.eye(384, dtype="float32"), np.zeros(384, dtype="float32"))
print(f"text-only bundle written to {args.out}/ ({len(S)} documents)")