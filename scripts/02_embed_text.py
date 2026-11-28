"""Embed document text (MiniLM chunks, mean-pooled) and queries. Resumable: re-run after any interruption.

  --source main   : official splits. Test = ALL test documents; train/valid = domain-stratified subsets.
  --source sample : the official 35k-document sample; also writes a domain-stratified 80/10/10 split.
"""
import argparse

import pandas as pd

from docmmir.core import ART, assign_split, ensure_dirs, load_sample, load_split, stratified_sample
from docmmir.encoders import TextEncoder, embed_docs

ap = argparse.ArgumentParser()
ap.add_argument("--source", choices=["main", "sample"], required=True)
ap.add_argument("--limit", type=int, default=0, help="debug: keep only the first N documents per subset")
ap.add_argument("--train", type=int, nargs=3, default=[30000, 20000, 10000], metavar=("WIKI", "ARXIV", "SLIDE"))
ap.add_argument("--valid", type=int, nargs=3, default=[2000, 1500, 1000], metavar=("WIKI", "ARXIV", "SLIDE"))
args = ap.parse_args()
ensure_dirs()

if args.source == "main":
    train, valid, test = load_split("train"), load_split("valid"), load_split("test")
    subsets = {
        "train": stratified_sample(train, dict(zip(["wiki", "arxiv", "slide"], args.train))),
        "valid": stratified_sample(valid, dict(zip(["wiki", "arxiv", "slide"], args.valid))),
        "test": test,
    }
    del train, valid
    if args.limit:
        subsets = {k: v.head(args.limit) for k, v in subsets.items()}
    cols = ["id", "domain", "title", "texts", "query"]
    for name, df in subsets.items():
        df[cols].reset_index(drop=True).to_parquet(ART / f"subset_main_{name}.parquet")   # small files reused by step 04
    enc = TextEncoder()
    embed_docs(pd.concat([subsets["test"], subsets["valid"], subsets["train"]]), "main", enc)
else:
    S = load_sample()
    if args.limit:
        S = S.sample(n=min(args.limit, len(S)), random_state=42).reset_index(drop=True)
    S["split"] = assign_split(S)
    S[["id", "domain", "title", "texts", "query", "images", "split"]].to_parquet(ART / "sample_docs.parquet")
    print(S.groupby(["domain", "split"]).size())
    embed_docs(S, "sample", TextEncoder())