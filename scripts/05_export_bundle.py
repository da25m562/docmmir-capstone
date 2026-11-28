"""Build the inference bundle (fused document vectors + query projection + metadata) used by the Docker image."""
import argparse

import pandas as pd

from docmmir.core import ART, ensure_dirs
from docmmir.encoders import load_image_matrix
from docmmir.fusion import embed_all, load_model, pack
from docmmir.serve import save_bundle

ap = argparse.ArgumentParser()
ap.add_argument("--model", default=str(ART / "model_B_fused.pt"))
ap.add_argument("--out", default="bundle")
ap.add_argument("--max-imgs", type=int, default=8)
args = ap.parse_args()
ensure_dirs()

S = pd.read_parquet(ART / "sample_docs.parquet")
V, has = load_image_matrix(S, args.max_imgs)
m = load_model(args.model)
_, D = embed_all(m, pack(S, "sample", V, has))
save_bundle(args.out, D, S["id"], S["title"], S["domain"],
            m.text_proj.weight.detach().cpu().numpy(), m.text_proj.bias.detach().cpu().numpy())
print(f"bundle written to {args.out}/ ({len(S)} documents, alpha={m.alpha().item():.3f})")