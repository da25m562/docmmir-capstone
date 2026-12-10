"""Frozen pretrained encoders: MiniLM (384-D text) and CLIP ViT-B/32 (512-D image + text).

`clip-ViT-B-32` in sentence-transformers is the OpenAI `clip-vit-base-patch32` model wrapped so that it encodes
PIL images and text. Both encoders are frozen; models are loaded lazily so e.g. `demo` never loads CLIP.
"""
from __future__ import annotations

import os

import numpy as np
import torch

from .utils import l2

MINILM_NAME = "sentence-transformers/all-MiniLM-L6-v2"
CLIP_ST_NAME = "clip-ViT-B-32"
CLIP_TOK_NAME = "openai/clip-vit-base-patch32"


class Encoders:
    def __init__(self, device: str = "cpu", batch: int = 128, fake: bool | None = None):
        self.device, self.batch = device, batch
        self.fake = bool(os.environ.get("DOCMMIR_FAKE_ENCODERS") == "1") if fake is None else fake
        self._minilm = self._clip = self._tok = None

    # ---- lazy loading ----
    def _load_st(self, name):
        if self.fake:
            from ._fake import FakeST
            m = FakeST(name, self.device)
        else:
            from sentence_transformers import SentenceTransformer
            m = SentenceTransformer(name, device=self.device)
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)
        return m

    @property
    def minilm(self):
        if self._minilm is None:
            self._minilm = self._load_st(MINILM_NAME)
            dim_fn = getattr(self._minilm, "get_embedding_dimension", None) or self._minilm.get_sentence_embedding_dimension
            assert dim_fn() == 384
        return self._minilm

    @property
    def clip(self):
        if self._clip is None:
            self._clip = self._load_st(CLIP_ST_NAME)
        return self._clip

    @property
    def clip_tok(self):
        if self._tok is None:
            if self.fake:
                from ._fake import FakeTok as T
            else:
                from transformers import CLIPTokenizerFast as T
            self._tok = T.from_pretrained(CLIP_TOK_NAME)
        return self._tok

    def clip_truncate(self, strs, max_len: int = 60):
        """CLIP's text tower accepts at most 77 tokens: truncate with CLIP's own tokenizer (with a safety margin)."""
        ids = self.clip_tok(list(strs), add_special_tokens=False, truncation=True, max_length=max_len)["input_ids"]
        return self.clip_tok.batch_decode(ids, skip_special_tokens=True)

    # ---- embedding ----
    def embed_text(self, which: str, texts, bs: int | None = None, progress: bool = False) -> torch.Tensor:
        """L2-normalised embeddings. which: 'minilm' | 'clip' (CLIP inputs are truncated to fit the text tower)."""
        texts = list(texts)
        model = self.minilm if which == "minilm" else self.clip
        if which == "clip":
            texts = self.clip_truncate(texts)
        e = model.encode(texts, batch_size=bs or self.batch, convert_to_numpy=True, show_progress_bar=progress)
        return torch.from_numpy(l2(np.asarray(e, dtype=np.float32)))

    def embed_images(self, pil_images, bs: int = 64) -> np.ndarray:
        e = self.clip.encode(list(pil_images), batch_size=bs, convert_to_numpy=True, show_progress_bar=False)
        return l2(np.asarray(e, dtype=np.float32))

    def mean_pool(self, which: str, chunk_lists, bs: int | None = None, desc: str = "") -> torch.Tensor:
        """Encode every chunk, L2-normalise, then mean-pool per document."""
        flat = [c for cs in chunk_lists for c in cs]
        e = self.embed_text(which, flat, bs=bs, progress=True)
        counts = torch.tensor([len(cs) for cs in chunk_lists], dtype=torch.float32)
        owner = torch.repeat_interleave(torch.arange(len(chunk_lists)), counts.long())
        out = torch.zeros(len(chunk_lists), e.shape[1]).index_add_(0, owner, e)
        return out / counts[:, None]
