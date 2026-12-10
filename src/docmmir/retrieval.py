"""Search over pre-computed fused document vectors (HNSW via FAISS, exact fallback) + BM25 for comparison."""
from __future__ import annotations

import numpy as np
import torch

from .baselines import BM25, zero_shot_clip_scores
from .config import Config
from .data import load_corpus
from .encoders import Encoders
from .features import load_features
from .metrics import ranks_from_scores
from .model import load_model, model_scores


class Retriever:
    def __init__(self, cfg: Config, device: str = "cpu", enc: Encoders | None = None):
        self.cfg, self.device = cfg, device
        docs, _, self.thumbs = load_corpus(cfg)
        self.docs = docs["test"]
        feats = load_features(cfg)["test"]
        self.model, _ = load_model(cfg, "full", device)
        Fd = {k: v.to(device) for k, v in feats.items() if k in ("q", "t", "v", "h")}
        with torch.no_grad():
            self.demb = self.model.enc_d(Fd["t"], Fd["v"], Fd["h"]).cpu().numpy().astype(np.float32)
        self.enc = enc or Encoders(device, cfg.encode_batch)
        self.bm25 = BM25([d["text"] for d in self.docs])
        self.index, self.use_faiss = None, False
        try:
            import faiss
            idx = faiss.IndexHNSWFlat(self.demb.shape[1], 32, faiss.METRIC_INNER_PRODUCT)
            idx.hnsw.efConstruction = 200
            idx.add(self.demb)
            idx.hnsw.efSearch = 128
            self.index, self.use_faiss = idx, True
        except Exception as e:  # faiss missing: exact search is fine at this scale
            print(f"[warn] faiss unavailable ({e!r}); using exact search")
        # rank of each test question's own document (for the 'random question' demo mode)
        self.ranks = {
            "Proposed": ranks_from_scores(model_scores(self.model, Fd).cpu()),
            "BM25": ranks_from_scores(torch.from_numpy(self.bm25.scores([d["query"] for d in self.docs]))),
        }
        if "t_clip" in feats and "q_clip" in feats:
            self.ranks["Zero-shot CLIP"] = ranks_from_scores(zero_shot_clip_scores(feats))

    @torch.no_grad()
    def encode_query(self, text: str) -> np.ndarray:
        q = self.enc.embed_text("minilm", [text]).to(self.device)
        return self.model.enc_q(q).cpu().numpy().astype(np.float32)

    def search(self, text: str, k: int = 5):
        q = self.encode_query(text)
        if self.use_faiss:
            sc, ix = self.index.search(q, k)
            return [(int(i), float(s)) for i, s in zip(ix[0], sc[0]) if i >= 0]
        s = (q @ self.demb.T)[0]
        return [(int(i), float(s[i])) for i in np.argsort(-s)[:k]]

    def search_bm25(self, text: str, k: int = 5):
        s = self.bm25.scores([text])[0]
        return [(int(i), float(s[i])) for i in np.argsort(-s)[:k]]
