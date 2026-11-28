"""Trainable multimodal fusion (the only trained part) + contrastive training on cached frozen features."""
from __future__ import annotations

import copy
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .core import device, metrics_from_ranks, ranks_dense
from .encoders import get_text_arrays


class FusionModel(nn.Module):
    """
    query    : normalize(text_proj(q))                                   (text_proj starts as identity)
    document : normalize(a * text_proj(t) + (1 - a) * img_proj(v)),  a = sigmoid(alpha_logit) or a fixed float
    documents without images use the text branch only.
    """

    def __init__(self, alpha: float | None = None, init_alpha: float = 0.8, d: int = 384, d_img: int = 512):
        super().__init__()
        self.text_proj = nn.Linear(d, d)
        self.img_proj = nn.Linear(d_img, d)
        with torch.no_grad():
            self.text_proj.weight.copy_(torch.eye(d))
            self.text_proj.bias.zero_()
        self.fixed_alpha = alpha
        self.alpha_logit = nn.Parameter(torch.tensor(math.log(init_alpha / (1 - init_alpha))))
        self.logit_scale = nn.Parameter(torch.tensor(math.log(10.0)))   # only used by the BCE ablation
        self.logit_bias = nn.Parameter(torch.tensor(-10.0))             # only used by the BCE ablation

    def alpha(self) -> torch.Tensor:
        if self.fixed_alpha is not None:
            return torch.as_tensor(self.fixed_alpha, dtype=torch.float32, device=self.text_proj.weight.device)
        return torch.sigmoid(self.alpha_logit)

    def encode_query(self, q: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.text_proj(q), dim=-1)

    def encode_doc(self, t: torch.Tensor, v: torch.Tensor, has_img: torch.Tensor) -> torch.Tensor:
        a, text = self.alpha(), self.text_proj(t)
        fused = torch.where(has_img[:, None], a * text + (1 - a) * self.img_proj(v), text)
        return F.normalize(fused, dim=-1)


def info_nce(q: torch.Tensor, d: torch.Tensor, tau: float) -> torch.Tensor:
    """Symmetric InfoNCE with in-batch negatives."""
    logits = q @ d.T / tau
    y = torch.arange(q.size(0), device=q.device)
    return 0.5 * (F.cross_entropy(logits, y) + F.cross_entropy(logits.T, y))


def sigmoid_bce(q: torch.Tensor, d: torch.Tensor, scale: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    """SigLIP-style pairwise BCE (ablation; the DocMMIR paper found BCE slightly better than InfoNCE)."""
    logits = (q @ d.T) * scale.exp() + bias
    target = torch.eye(q.size(0), device=q.device)
    return F.binary_cross_entropy_with_logits(logits, target, reduction="sum") / q.size(0)


def pack(df, store: str, V: np.ndarray | None = None, has: np.ndarray | None = None) -> dict:
    """Cached features of df (rows aligned) as CPU tensors. Without V/has the model is text-only."""
    T, Q = get_text_arrays(df, store)
    if V is None:
        V, has = np.zeros((len(df), 512), "float32"), np.zeros(len(df), bool)
    f = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32))
    return {"q": f(Q), "t": f(T), "v": f(V), "h": torch.from_numpy(np.asarray(has, dtype=bool))}


@torch.no_grad()
def embed_all(m: FusionModel, X: dict, dev: str | None = None):
    dev = dev or device()
    m.eval().to(dev)
    q = m.encode_query(X["q"].to(dev))
    d = m.encode_doc(X["t"].to(dev), X["v"].to(dev), X["h"].to(dev))
    return q.cpu().numpy(), d.cpu().numpy()


def eval_mrr10(m: FusionModel, X: dict) -> float:
    q, d = embed_all(m, X)
    return metrics_from_ranks(ranks_dense(q, d, np.arange(len(q))))["MRR@10"]


def train_fusion(tr: dict, va: dict, epochs: int = 15, lr: float = 2e-4, bs: int = 1024, tau: float = 0.05,
                 patience: int = 3, alpha: float | None = None, loss: str = "infonce", seed: int = 0,
                 verbose: bool = True) -> FusionModel:
    """Train only the fusion layer; keep the checkpoint with the best validation MRR@10."""
    assert loss in ("infonce", "bce")
    torch.manual_seed(seed)
    dev = device()
    n = tr["q"].size(0)
    bs = min(bs, n)
    m = FusionModel(alpha=alpha).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.0)   # no decay: it would pull the identity init to zero
    best, state, bad = -1.0, None, 0
    for ep in range(epochs):
        m.train()
        perm = torch.randperm(n)
        last = float("nan")
        for i in range(0, n - bs + 1, bs):
            ix = perm[i:i + bs]
            q = m.encode_query(tr["q"][ix].to(dev))
            d = m.encode_doc(tr["t"][ix].to(dev), tr["v"][ix].to(dev), tr["h"][ix].to(dev))
            l = info_nce(q, d, tau) if loss == "infonce" else sigmoid_bce(q, d, m.logit_scale, m.logit_bias)
            opt.zero_grad()
            l.backward()
            opt.step()
            last = l.item()
        score = eval_mrr10(m, va)
        if verbose:
            print(f"epoch {ep:2d} | loss {last:.4f} | val MRR@10 {score:.4f} | alpha {m.alpha().item():.3f}", flush=True)
        if score > best:
            best, state, bad = score, copy.deepcopy(m.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    m.load_state_dict(state)
    return m.eval()


def save_model(m: FusionModel, path) -> None:
    torch.save({"state": m.state_dict(), "fixed_alpha": m.fixed_alpha}, path)


def load_model(path, dev: str | None = None) -> FusionModel:
    ck = torch.load(path, map_location=dev or "cpu")
    m = FusionModel(alpha=ck["fixed_alpha"])
    m.load_state_dict(ck["state"])
    return m.eval()