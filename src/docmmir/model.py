"""Trainable fusion layer on top of frozen features, trained with a symmetric InfoNCE loss (in-batch negatives)."""
from __future__ import annotations

import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import Config
from .metrics import ranks_from_scores, summarize
from .utils import set_seed

N_PARAMS_FULL = 344_833   # 384*384+384 (text proj) + 512*384+384 (image proj) + 1 (alpha logit)

# name -> (mode, loss)
VARIANTS = {
    "full": ("full", "nce"),           # proposed model
    "text": ("text", "nce"),           # ablation: no visual information
    "image": ("image", "nce"),         # ablation: no textual information
    "full_bce": ("full", "bce"),       # ablation: SigLIP-style pairwise BCE instead of InfoNCE
}


class Fusion(nn.Module):
    """Text projection 384x384 (identity init -> starts as frozen MiniLM), image projection 512->384 and a fusion
    weight alpha = sigmoid(theta), alpha0 = 0.8:  d = alpha * W_t t + (1 - alpha) * W_i v.
    Documents without an image use the text branch only; questions go through the same text projection."""

    def __init__(self, mode: str = "full", loss: str = "nce", alpha0: float = 0.8):
        super().__init__()
        self.mode, self.loss = mode, loss
        self.Wt = nn.Linear(384, 384)
        self.Wi = nn.Linear(512, 384)
        with torch.no_grad():
            self.Wt.weight.copy_(torch.eye(384))
            self.Wt.bias.zero_()
        self.theta = nn.Parameter(torch.tensor(math.log(alpha0 / (1 - alpha0))))
        if loss == "bce":   # learnable scale s and bias b (SigLIP-style)
            self.log_s = nn.Parameter(torch.tensor(math.log(10.0)))
            self.b = nn.Parameter(torch.tensor(-10.0))

    def alpha(self) -> torch.Tensor:
        return torch.sigmoid(self.theta)

    def enc_q(self, q):
        return F.normalize(self.Wt(q), dim=-1)

    def enc_d(self, t, v, h):
        tt, vv, a = self.Wt(t), self.Wi(v), self.alpha()
        if self.mode == "full":
            d = torch.where(h[:, None], a * tt + (1 - a) * vv, tt)
        elif self.mode == "text":
            d = tt
        elif self.mode == "image":
            d = vv
        else:
            raise ValueError(self.mode)
        return F.normalize(d, dim=-1)


@torch.no_grad()
def model_scores(m: Fusion, Fd: dict) -> torch.Tensor:
    m.eval()
    return m.enc_q(Fd["q"]) @ m.enc_d(Fd["t"], Fd["v"], Fd["h"]).T


def train_variant(cfg: Config, feats: dict, device: str, mode="full", loss="nce", epochs=None, log=print):
    """Train on the train split; keep the checkpoint with the best validation MRR@10 (epoch 0 = frozen MiniLM)."""
    epochs = epochs or cfg.epochs
    set_seed(cfg.seed)
    TR = {k: v.to(device) for k, v in feats["train"].items() if k in ("q", "t", "v", "h")}
    VA = {k: v.to(device) for k, v in feats["valid"].items() if k in ("q", "t", "v", "h")}
    m = Fusion(mode, loss, cfg.alpha0).to(device)
    opt = torch.optim.AdamW(m.parameters(), lr=cfg.lr, weight_decay=0.0)
    N, B, tau = len(TR["q"]), cfg.batch, cfg.tau
    val = lambda: summarize(ranks_from_scores(model_scores(m, VA)))["MRR@10"]
    best_mrr = val()
    best_state = copy.deepcopy(m.state_dict())
    hist = [(0, float("nan"), best_mrr)]
    for ep in range(1, epochs + 1):
        m.train()
        perm = torch.randperm(N, device=device)
        tot, nb = 0.0, 0
        for i in range(0, N, B):
            idx = perm[i : i + B]
            if len(idx) < 2:
                continue
            q = m.enc_q(TR["q"][idx])
            d = m.enc_d(TR["t"][idx], TR["v"][idx], TR["h"][idx])
            sim = q @ d.T
            y = torch.arange(len(idx), device=device)
            if loss == "nce":   # L = 1/2 (L_q->d + L_d->q)
                l = 0.5 * (F.cross_entropy(sim / tau, y) + F.cross_entropy(sim.T / tau, y))
            else:               # -1/B sum_ij [y log s(z) + (1-y) log(1-s(z))],  z = s * cos + b
                z = m.log_s.exp() * sim + m.b
                l = F.binary_cross_entropy_with_logits(z, torch.eye(len(idx), device=device), reduction="sum") / len(idx)
            opt.zero_grad()
            l.backward()
            opt.step()
            tot += l.item()
            nb += 1
        v = val()
        hist.append((ep, tot / max(nb, 1), v))
        if v > best_mrr:
            best_mrr, best_state = v, copy.deepcopy(m.state_dict())
        if ep == 1 or ep % 5 == 0 or ep == epochs:
            log(f"  [{mode}/{loss}] epoch {ep:3d}  loss {tot / max(nb, 1):.4f}  val MRR@10 {v:.4f}")
    m.load_state_dict(best_state)
    log(f"  [{mode}/{loss}] best val MRR@10 {best_mrr:.4f} (epoch 0 = frozen MiniLM: {hist[0][2]:.4f})  "
        f"alpha={m.alpha().item():.3f}")
    return m, dict(best_val_mrr10=best_mrr, frozen_val_mrr10=hist[0][2], history=hist)


def save_model(cfg: Config, name: str, m: Fusion, info: dict) -> None:
    d = cfg.path("models")
    d.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state=m.state_dict(), mode=m.mode, loss=m.loss, **info), d / f"{name}.pt")


def load_model(cfg: Config, name: str, device: str = "cpu"):
    p = cfg.path("models", f"{name}.pt")
    if not p.exists():
        raise SystemExit(f"{p} not found - run `docmmir train` first")
    ck = torch.load(p, map_location=device)
    m = Fusion(ck["mode"], ck["loss"]).to(device)
    m.load_state_dict(ck["state"])
    m.eval()
    return m, ck
