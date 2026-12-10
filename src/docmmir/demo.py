"""Command-line live demo: type a question, see the ranked documents (proposed model vs BM25)."""
from __future__ import annotations

import io
import random
import sys

from PIL import Image

from .config import Config
from .retrieval import Retriever

HELP = """commands:
  <any text>             search the demo corpus with your question
  :random [domain] [img] random held-out test question (domain: wiki|arxiv|slide; 'img' = documents with images)
  :examples              show example documents/questions per domain
  :k N                   number of results to show (default 5)
  :bm25 on|off           show / hide the BM25 baseline list
  :help   :quit"""


def _c(txt: str, code: str, on: bool) -> str:
    return f"\033[{code}m{txt}\033[0m" if on else txt


def format_results(title, hits, docs, gt_idx=None, color=False, width=100) -> str:
    out = [_c(f"-- {title}", "1", color)]
    for r, (i, s) in enumerate(hits, 1):
        d = docs[i]
        flag = "  <== ground truth" if gt_idx == i else ""
        head = f"{r:>2}. [{d['domain']:<5}] {s:7.3f}  {(d['title'] or '(untitled)')[:60]}  [{len(d['img_keys'])} img]{flag}"
        out.append(_c(head, "32", color) if gt_idx == i else head)
        snip = " ".join(d["text"].split())[:width]
        if snip:
            out.append(f"      {snip}{'...' if len(d['text']) > width else ''}")
    return "\n".join(out)


def save_montage(hits, docs, thumbs, path) -> bool:
    """Save a contact sheet of the thumbnails of the retrieved documents (one row per result)."""
    rows = []
    for i, _ in hits:
        ims = [Image.open(io.BytesIO(thumbs[k])).convert("RGB") for k in docs[i]["img_keys"][:4] if k in thumbs]
        rows.append(ims)
    if not any(rows):
        return False
    H, W = 120, 4 * 130
    canvas = Image.new("RGB", (W, H * len(rows)), "white")
    for r, ims in enumerate(rows):
        x = 0
        for im in ims:
            im.thumbnail((125, H - 4))
            canvas.paste(im, (x, r * H + 2))
            x += 130
    canvas.save(path)
    return True


def show(R: Retriever, text: str, k: int, with_bm25: bool, gt_idx=None, montage: str | None = None, color=False):
    print(_c(f"\nQuestion: {text}", "1;36", color))
    hits = R.search(text, k)
    print(format_results("Proposed: MiniLM + CLIP fusion (HNSW)", hits, R.docs, gt_idx, color))
    if with_bm25:
        print(format_results("Baseline: BM25", R.search_bm25(text, k), R.docs, gt_idx, color))
    if montage and save_montage(hits, R.docs, R.thumbs, montage):
        print(f"(thumbnails of the proposed top-{k} saved to {montage})")


def random_question(R: Retriever, domain=None, need_img=False, rng=random):
    elig = [i for i, d in enumerate(R.docs) if (domain is None or d["domain"] == domain) and (not need_img or d["img_keys"])]
    return rng.choice(elig) if elig else None


def examples(R: Retriever, n: int = 3) -> None:
    for dm in ("wiki", "arxiv", "slide"):
        print(f"--- {dm} ---")
        for d in [x for x in R.docs if x["domain"] == dm][:n]:
            print(f"  * {d['title'][:60]} | {d['query'][:100]}")
    print("--- with images ---")
    for d in [x for x in R.docs if x["img_keys"]][:n]:
        print(f"  * {d['domain']} {d['title'][:50]} | {d['query'][:90]}")


def one_random(R, domain, need_img, k, with_bm25, montage, color):
    idx = random_question(R, domain, need_img)
    if idx is None:
        print("no test document matches that filter")
        return
    d = R.docs[idx]
    print(f"\nGround-truth document: [{d['domain']}] {d['title']}")
    parts = [f"Proposed: {int(R.ranks['Proposed'][idx])}", f"BM25: {int(R.ranks['BM25'][idx])}"]
    if "Zero-shot CLIP" in R.ranks:
        parts.append(f"Zero-shot CLIP: {int(R.ranks['Zero-shot CLIP'][idx])}")
    print(f"Rank of the ground truth -> {' | '.join(parts)}   (pool of {len(R.docs)} documents)")
    show(R, d["query"], k, with_bm25, gt_idx=idx, montage=montage, color=color)


def repl(cfg: Config, device: str, k: int = 5, montage: bool = False, color: bool | None = None) -> None:
    color = sys.stdout.isatty() if color is None else color
    print("loading model and index ...")
    R = Retriever(cfg, device)
    mpath = str(cfg.path("last_results.png")) if montage else None
    with_bm25 = True
    print(f"ready: {len(R.docs)} candidate documents ({'FAISS HNSW' if R.use_faiss else 'exact'} search).\n{HELP}\n")
    while True:
        try:
            line = input(_c("question> ", "1;33", color)).strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue
        if line in (":quit", ":q", ":exit"):
            break
        if line == ":help":
            print(HELP)
        elif line == ":examples":
            examples(R)
        elif line.startswith(":k"):
            try:
                k = max(1, int(line.split()[1]))
            except Exception:
                print("usage: :k 5")
        elif line.startswith(":bm25"):
            with_bm25 = not line.endswith("off")
            print("BM25 list:", "on" if with_bm25 else "off")
        elif line.startswith(":random"):
            args = line.split()[1:]
            dom = next((a for a in args if a in ("wiki", "arxiv", "slide")), None)
            one_random(R, dom, "img" in args, k, with_bm25, mpath, color)
        elif line.startswith(":"):
            print("unknown command; :help")
        else:
            show(R, line, k, with_bm25, montage=mpath, color=color)
