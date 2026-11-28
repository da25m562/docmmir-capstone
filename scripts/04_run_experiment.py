"""Train the fusion model(s) and evaluate every system.

  --experiment A : text only, official splits, pool = the 19,204 test documents
                   (BM25, frozen MiniLM, trained text-only)
  --experiment B : multimodal, official sample (80/10/10), pool = all sample documents
                   (BM25, zero-shot CLIP, frozen MiniLM, trained text-only, trained text+image, alpha sweep, BCE ablation)
"""
import argparse

import numpy as np
import pandas as pd

from docmmir.core import (ART, bm25_ranks, bootstrap_ci, doc_texts, ensure_dirs, metrics_from_ranks, queries,
                          ranks_dense)
from docmmir.encoders import ClipEncoder, get_text_arrays, load_image_matrix
from docmmir.fusion import embed_all, pack, save_model, train_fusion

ap = argparse.ArgumentParser()
ap.add_argument("--experiment", choices=["A", "B"], required=True)
ap.add_argument("--epochs", type=int, default=15)
ap.add_argument("--lr", type=float, default=2e-4)
ap.add_argument("--tau", type=float, default=0.05)
ap.add_argument("--bs", type=int, default=1024)
ap.add_argument("--max-imgs", type=int, default=8)
ap.add_argument("--quick", action="store_true", help="B only: skip the alpha sweep and the BCE ablation")
args = ap.parse_args()
ensure_dirs()
hp = dict(epochs=args.epochs, lr=args.lr, tau=args.tau, bs=args.bs)


def summarize(R: dict, domains: np.ndarray, name: str) -> None:
    rows, per = [], []
    for system, r in R.items():
        lo, hi = bootstrap_ci(r)
        rows.append({"system": system, "n_queries": len(r), **{k: round(v, 4) for k, v in metrics_from_ranks(r).items()},
                     "MRR_95CI": f"[{lo:.3f},{hi:.3f}]"})
        for dom in sorted(set(domains)):
            sel = domains == dom
            per.append({"system": system, "domain": dom, "n_queries": int(sel.sum()),
                        **{k: round(v, 4) for k, v in metrics_from_ranks(r[sel]).items()}})
    overall = pd.DataFrame(rows)
    overall.to_csv(ART / f"results_{name}_overall.csv", index=False)
    pd.DataFrame(per).to_csv(ART / f"results_{name}_by_domain.csv", index=False)
    np.savez(ART / f"ranks_{name}.npz", names=np.array(list(R)), ranks=np.stack(list(R.values())))
    print("\n" + overall.to_string(index=False))
    print(f"\nsaved {ART / f'results_{name}_overall.csv'} and results_{name}_by_domain.csv")


def run_a() -> None:
    tr, va, te = (pd.read_parquet(ART / f"subset_main_{k}.parquet") for k in ("train", "valid", "test"))
    T, Q = get_text_arrays(te, "main")
    gold = np.arange(len(te))
    R = {"BM25": bm25_ranks(doc_texts(te), queries(te), gold),
         "Frozen MiniLM (no training)": ranks_dense(Q, T, gold)}
    m = train_fusion(pack(tr, "main"), pack(va, "main"), **hp)
    save_model(m, ART / "model_A_text.pt")
    q, d = embed_all(m, pack(te, "main"))
    R["Trained text-only (InfoNCE)"] = ranks_dense(q, d, gold)
    summarize(R, te["domain"].values, "A")


def run_b() -> None:
    S = pd.read_parquet(ART / "sample_docs.parquet")
    V, has = load_image_matrix(S, args.max_imgs)
    print(f"documents with >=1 image embedding: {has.mean():.3f}")
    M = {k: (S["split"] == k).values for k in ("train", "valid", "test")}
    gold = np.where(M["test"])[0]                      # each test query's document = its own row of the pool S
    test_df = S[M["test"]].reset_index(drop=True)
    T, Q = get_text_arrays(S, "sample")
    R: dict[str, np.ndarray] = {}

    R["BM25"] = bm25_ranks(doc_texts(S), queries(test_df), gold)
    R["Frozen MiniLM (no training)"] = ranks_dense(Q[M["test"]], T, gold)

    clip = ClipEncoder()                                # zero-shot CLIP: no projection, no training
    Dz = clip.text_features(doc_texts(S))               # first 77 tokens of the document text
    Dz[has] = 0.5 * Dz[has] + 0.5 * V[has]
    Dz /= np.linalg.norm(Dz, axis=1, keepdims=True)
    R["Zero-shot CLIP ViT-B/32"] = ranks_dense(clip.text_features(queries(test_df)), Dz, gold)
    del clip

    def fit(use_img: bool, tag: str, **kw):
        extra = (V, has) if use_img else ()
        sub = lambda mask: pack(S[mask], "sample", *((V[mask], has[mask]) if use_img else ()))
        m = train_fusion(sub(M["train"]), sub(M["valid"]), **{**hp, **kw})
        save_model(m, ART / f"model_B_{tag}.pt")
        q, d = embed_all(m, pack(S, "sample", *extra))
        return m, ranks_dense(q[M["test"]], d, gold)

    print("\n== trained text-only ==")
    _, R["Trained text-only (InfoNCE)"] = fit(False, "text")
    print("\n== trained text+image, learnable alpha ==")
    m, R["Trained text+image, learned alpha (InfoNCE)"] = fit(True, "fused")
    print(f"learned alpha = {m.alpha().item():.3f}")
    q_f, d_f = embed_all(m, pack(S, "sample", V, has))
    np.savez(ART / "embeddings_B_fused.npz", q=q_f[M["test"]], d=d_f, gold=gold)
    if not args.quick:
        for a in (0.0, 0.5, 0.7, 0.8, 0.9):                     # alpha=0.0 -> image-only documents ("without text" ablation)
            print(f"\n== fixed alpha {a} ==")
            _, R[f"Trained text+image, fixed alpha={a}"] = fit(True, f"alpha{a}", alpha=a)
        print("\n== BCE ablation ==")
        _, R["Trained text+image, learned alpha (BCE)"] = fit(True, "fused_bce", loss="bce")

    summarize(R, test_df["domain"].values, "B")
    r_f, r_t = R["Trained text+image, learned alpha (InfoNCE)"], R["Trained text-only (InfoNCE)"]
    print(f"queries where images improved the rank: {(r_f < r_t).mean():.3f} | made it worse: {(r_f > r_t).mean():.3f}")
    err = test_df.assign(rank=r_f, query_clean=queries(test_df), rank_text_only=r_t)
    err[["id", "domain", "title", "query_clean", "rank", "rank_text_only"]].sort_values("rank", ascending=False) \
        .head(200).to_csv(ART / "errors_B_worst200.csv", index=False)


run_a() if args.experiment == "A" else run_b()