"""Unit tests that need no GPU and no internet. Run: python -m pytest -q"""
import io
import os
import shutil
import tarfile

import numpy as np
import pandas as pd
import pytest

from docmmir.core import (assign_split, bm25_ranks, chunk_text, clean_query, metrics_from_ranks, pick_paths,
                          rank_of_gold, ranks_dense)
from docmmir.tar_stream import iter_tar_members


def test_clean_query():
    assert clean_query("Q: what is x?") == "what is x?"
    assert clean_query(["Q: first", "second"]) == "first"
    assert clean_query("plain") == "plain"


def test_chunking_and_image_picking():
    assert chunk_text([]) == [""]
    assert chunk_text([None, ""]) == [""]
    assert len(chunk_text(["w " * 400, "x " * 100])) == 3
    assert len(chunk_text(["z " * 5000])) == 8                       # capped at 8 chunks
    assert pick_paths(["a", "b"], 8) == ["a", "b"]
    picked = pick_paths([f"i{k}" for k in range(100)], 8)
    assert len(picked) == 8 and picked[0] == "i0" and picked[-1] == "i99"


def test_metrics_match_brute_force():
    rng = np.random.default_rng(0)
    scores = rng.normal(size=(200, 300))
    gold = rng.integers(0, 300, size=200)
    scores[np.arange(200), gold] += rng.uniform(0, 4, size=200)
    ranks = rank_of_gold(scores, gold)
    order = np.argsort(-scores, axis=1)
    brute = np.array([np.where(order[i] == gold[i])[0][0] + 1 for i in range(200)])
    assert (ranks == brute).all()
    m = metrics_from_ranks(ranks)
    assert m["Recall@100"] >= m["Recall@10"] >= m["Recall@5"] >= m["Recall@1"]
    assert abs(m["nDCG@10"] - np.mean([1 / np.log2(r + 1) if r <= 10 else 0 for r in ranks])) < 1e-12
    Qe, De = rng.normal(size=(50, 8)).astype("float32"), rng.normal(size=(60, 8)).astype("float32")
    g = rng.integers(0, 60, size=50)
    assert (ranks_dense(Qe, De, g, chunk=7) == rank_of_gold(Qe @ De.T, g)).all()


def test_known_ranks():
    m = metrics_from_ranks(np.array([1, 2, 4, 20]))
    assert m["Recall@1"] == 0.25 and m["Recall@5"] == 0.75 and m["Recall@10"] == 0.75
    assert abs(m["MRR"] - (1 + 0.5 + 0.25 + 0.05) / 4) < 1e-12
    assert abs(m["MRR@10"] - (1 + 0.5 + 0.25) / 4) < 1e-12


def test_assign_split_is_stratified_and_deterministic():
    df = pd.DataFrame({"domain": ["a"] * 100 + ["b"] * 50})
    s1, s2 = assign_split(df), assign_split(df)
    assert (s1 == s2).all()
    for dom, n in (("a", 100), ("b", 50)):
        sel = df["domain"].values == dom
        assert (s1[sel] == "test").sum() == n // 10 and (s1[sel] == "valid").sum() == n // 10


def test_tar_stream_roundtrip_and_prefix(tmp_path):
    from PIL import Image

    src = tmp_path / "image"
    names = []
    for i in range(40):
        d = src / f"{i % 4:02d}"
        d.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (30 + i, 40), (i * 5 % 255, 10, 90)).save(d / f"h{i:03d}.png")
        names.append(f"image/{i % 4:02d}/h{i:03d}.png")
    tar_path = tmp_path / "image.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        tf.add(src, arcname="image")
    data = tar_path.read_bytes()
    size = len(data) // 4 + 1
    parts = []
    for k in range(0, len(data), size):
        p = tmp_path / f"part{len(parts):02d}"
        p.write_bytes(data[k:k + size])
        parts.append(p)

    def fetch(i):                                        # simulates a download into a temp location
        dst = tmp_path / f"dl{i:02d}"
        shutil.copy(parts[i], dst)
        return str(dst)

    got = {n: b for n, b in iter_tar_members(fetch, range(len(parts)))}
    assert set(got) == set(names)
    for blob in got.values():
        Image.open(io.BytesIO(blob)).load()
    assert not [f for f in os.listdir(tmp_path) if f.startswith("dl")]          # parts were deleted after use
    prefix = list(iter_tar_members(fetch, range(2)))                             # reading only a prefix must end cleanly
    assert 0 < len(prefix) < len(names)
    for _, blob in prefix:
        Image.open(io.BytesIO(blob)).load()                                      # no truncated members are yielded


def test_bm25_full_ranking():
    pytest.importorskip("bm25s")
    rng = np.random.default_rng(0)
    vocab = [f"w{i}" for i in range(500)]
    docs, qs = [], []
    for _ in range(300):
        core = list(rng.choice(vocab, 8, replace=False))
        docs.append(" ".join(core + list(rng.choice(vocab, 40))))
        qs.append(" ".join(core[:5]) + " unseenword")
    qs[3] = "only unseen tokens"
    ranks = bm25_ranks(docs, qs, np.arange(300))
    assert ranks.shape == (300,) and (np.delete(ranks, 3) <= 10).mean() > 0.9


def _fake_bundle(tmp_path, n=200, d=384):
    from docmmir.serve import save_bundle

    rng = np.random.default_rng(1)
    D = rng.normal(size=(n, d)).astype("float32")
    D /= np.linalg.norm(D, axis=1, keepdims=True)
    save_bundle(tmp_path, D, [f"id{i}" for i in range(n)], [f"title {i}" for i in range(n)], ["wiki"] * n,
                np.eye(d, dtype="float32"), np.zeros(d, dtype="float32"))
    return D


def test_retriever_exact(tmp_path):
    from docmmir.serve import Retriever

    D = _fake_bundle(tmp_path)
    r = Retriever(tmp_path, "exact", encoder=lambda s: np.stack([D[42] for _ in s]))
    hits = r.search("Q: anything", k=5)
    assert [h["rank"] for h in hits] == [1, 2, 3, 4, 5] and hits[0]["doc_id"] == "id42"
    assert hits[0]["score"] >= hits[1]["score"]


def test_retriever_chroma_matches_exact(tmp_path):
    pytest.importorskip("chromadb")
    from docmmir.serve import Retriever

    D = _fake_bundle(tmp_path)
    enc = lambda s: np.stack([D[7] + 0.05 for _ in s])
    ex = Retriever(tmp_path, "exact", encoder=enc).search("q", 10)
    ch = Retriever(tmp_path, "chroma", encoder=enc).search("q", 10)
    assert ex[0]["doc_id"] == ch[0]["doc_id"] == "id7"
    assert len({h["doc_id"] for h in ex} & {h["doc_id"] for h in ch}) >= 9


def test_fusion_model_and_training():
    torch = pytest.importorskip("torch")
    from docmmir.fusion import FusionModel, info_nce, train_fusion

    m = FusionModel()
    x = torch.randn(6, 384)
    assert torch.allclose(m.text_proj(x), x, atol=1e-5)                          # identity init
    d = m.encode_doc(x, torch.randn(6, 512), torch.tensor([True, True, False, False, True, False]))
    assert d.shape == (6, 384) and torch.allclose(d.norm(dim=1), torch.ones(6), atol=1e-5)
    assert torch.allclose(d[2], torch.nn.functional.normalize(x[2], dim=0), atol=1e-5)   # no image -> text only
    assert info_nce(m.encode_query(x), d, 0.05).item() > 0

    g = torch.Generator().manual_seed(0)
    n = 1500
    topic = torch.randn(n, 384, generator=g)
    mk = lambda sl: {"q": (topic + 0.8 * torch.randn(n, 384, generator=g))[sl],
                     "t": (topic + 1.5 * torch.randn(n, 384, generator=g))[sl],
                     "v": torch.randn(n, 512, generator=g)[sl], "h": torch.zeros(n, dtype=torch.bool)[sl]}
    tr, va = mk(slice(0, 1200)), mk(slice(1200, n))
    model = train_fusion(tr, va, epochs=3, bs=256, verbose=False)
    assert isinstance(model, FusionModel)