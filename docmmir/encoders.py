"""Frozen encoders (MiniLM text, CLIP image/text) and the cached text-embedding store."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .core import ART, chunk_text, device, pick_paths, queries

MINILM = "sentence-transformers/all-MiniLM-L6-v2"   # 384-d, max 256 word-pieces
CLIP = "openai/clip-vit-base-patch32"                # 512-d joint space


class TextEncoder:
    """MiniLM. Outputs are L2-normalised 384-d vectors."""

    def __init__(self, dev: str | None = None):
        from sentence_transformers import SentenceTransformer

        self.dev = dev or device()
        self.model = SentenceTransformer(MINILM, device=self.dev)

    def encode(self, strings, batch_size: int = 64, bar: bool = False) -> np.ndarray:
        return self.model.encode(list(strings), batch_size=batch_size, convert_to_numpy=True,
                                 normalize_embeddings=True, show_progress_bar=bar)

    def encode_documents(self, texts_list, batch_size: int = 64, bar: bool = False) -> np.ndarray:
        """texts_list: one list of paragraphs per document -> (N, 384), mean-pooled over each document's chunks."""
        chunks, counts = [], []
        for texts in texts_list:
            c = chunk_text(texts)
            chunks += c
            counts.append(len(c))
        emb = self.encode(chunks, batch_size, bar)
        starts = np.r_[0, np.cumsum(counts)[:-1]]
        return np.add.reduceat(emb, starts, axis=0) / np.array(counts)[:, None]


class ClipEncoder:
    """OpenAI CLIP ViT-B/32 (frozen). Image and text features are L2-normalised 512-d vectors."""

    def __init__(self, dev: str | None = None):
        import torch
        from transformers import CLIPModel, CLIPProcessor, CLIPTokenizer

        self.torch, self.dev = torch, dev or device()
        self.model = CLIPModel.from_pretrained(CLIP).to(self.dev).eval()
        self.proc = CLIPProcessor.from_pretrained(CLIP)
        self.tok = CLIPTokenizer.from_pretrained(CLIP)
        for p in self.model.parameters():
            p.requires_grad = False

    def image_features(self, pils) -> np.ndarray:
        torch = self.torch
        with torch.no_grad():
            px = self.proc(images=pils, return_tensors="pt")["pixel_values"].to(self.dev)
            f = self.model.get_image_features(pixel_values=px)
            assert f.ndim == 2 and f.shape[-1] == 512, f"unexpected CLIP image feature shape {tuple(f.shape)}"
            return torch.nn.functional.normalize(f.float(), dim=-1).cpu().numpy()

    def text_features(self, strings, batch_size: int = 256) -> np.ndarray:
        torch, out, strings = self.torch, [], list(strings)
        with torch.no_grad():
            for s in range(0, len(strings), batch_size):
                enc = self.tok(strings[s:s + batch_size], padding=True, truncation=True, max_length=77,
                               return_tensors="pt").to(self.dev)
                f = self.model.get_text_features(**enc)
                assert f.ndim == 2 and f.shape[-1] == 512, f"unexpected CLIP text feature shape {tuple(f.shape)}"
                out.append(torch.nn.functional.normalize(f.float(), dim=-1).cpu().numpy())
        return np.concatenate(out)


# ----------------------------------------------------------------------------- cached text embeddings
def _store_path(store: str):
    return ART / f"text_{store}.npz"


def load_store(store: str) -> dict:
    p = _store_path(store)
    if p.exists():
        z = np.load(p)
        return {"ids": list(z["ids"]), "T": z["T"], "Q": z["Q"]}
    return {"ids": [], "T": np.zeros((0, 384), "float32"), "Q": np.zeros((0, 384), "float32")}


def embed_docs(df: pd.DataFrame, store: str, enc: TextEncoder, shard: int = 2000) -> None:
    """Embed documents (mean-pooled MiniLM chunks) and their queries. Resumable: cached ids are skipped."""
    s = load_store(store)
    todo = df[~df["id"].astype(str).isin(set(s["ids"]))]
    print(f"[text:{store}] {len(todo)} documents to embed, {len(s['ids'])} cached", flush=True)
    for a in range(0, len(todo), shard):
        part = todo.iloc[a:a + shard]
        T = enc.encode_documents(list(part["texts"]), bar=True)
        Q = enc.encode(queries(part), batch_size=128)
        s["ids"] += part["id"].astype(str).tolist()
        s["T"] = np.vstack([s["T"], T.astype("float32")])
        s["Q"] = np.vstack([s["Q"], Q.astype("float32")])
        np.savez(_store_path(store), ids=np.array(s["ids"]), T=s["T"], Q=s["Q"])   # checkpoint after every shard
        print(f"[text:{store}] cached {len(s['ids'])} documents", flush=True)


def get_text_arrays(df: pd.DataFrame, store: str):
    """(T, Q) aligned to df's row order. T is re-normalised after chunk mean-pooling."""
    z = np.load(_store_path(store))
    pos = {i: k for k, i in enumerate(z["ids"])}
    rows = [pos[str(i)] for i in df["id"]]
    T = z["T"][rows]
    T = T / np.linalg.norm(T, axis=1, keepdims=True)
    return T.astype("float32"), z["Q"][rows].astype("float32")


def load_image_matrix(S: pd.DataFrame, max_imgs: int = 8):
    """Mean CLIP image vector per document from the cached per-image embeddings. Returns (V, has_image)."""
    z = np.load(ART / "img_emb_sample.npz")
    idx = {n: i for i, n in enumerate(z["names"])}
    E = z["E"].astype("float32")
    V = np.zeros((len(S), 512), "float32")
    has = np.zeros(len(S), bool)
    for i, paths in enumerate(S["images"]):
        hit = [idx[p] for p in pick_paths(paths, max_imgs) if p in idx]
        if hit:
            v = E[hit].mean(0)
            V[i], has[i] = v / np.linalg.norm(v), True
    return V, has