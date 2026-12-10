"""Notebook live demo (Jupyter / Colab): text box, Search, domain filter, random held-out question, and result tables
with inline image thumbnails. Same interface as the original demo notebook, backed by the repository's Retriever.

    from docmmir.notebook_ui import launch
    demo = launch("/content/workdir")
"""
from __future__ import annotations

import base64
import html
import random

from .config import resolve_config
from .retrieval import Retriever
from .utils import pick_device


def thumbs_html(d: dict, thumbs: dict, n: int = 3) -> str:
    out = ""
    for k in d["img_keys"][:n]:
        b = thumbs.get(k)
        if b:
            out += (f'<img src="data:image/jpeg;base64,{base64.b64encode(b).decode()}" '
                    f'style="height:64px;margin:3px 4px 0 0;border-radius:4px;border:1px solid #8886">')
    return out


def results_html(title: str, hits, docs: list, thumbs: dict, gt_idx=None) -> str:
    rows = ""
    for r, (i, s) in enumerate(hits, 1):
        d = docs[i]
        bg = "background:rgba(46,160,67,.22);" if gt_idx == i else ""
        snip = html.escape(d["text"][:220]) + ("…" if len(d["text"]) > 220 else "")
        rows += (f"<tr style='{bg}'><td style='padding:6px;vertical-align:top'>{r}</td>"
                 f"<td style='padding:6px;vertical-align:top'>{s:.3f}</td>"
                 f"<td style='padding:6px;vertical-align:top'>{html.escape(d['domain'])}</td>"
                 f"<td style='padding:6px;text-align:left'><b>{html.escape(d['title'] or '(untitled)')}</b>"
                 f"<br><span style='opacity:.75;font-size:12px'>{snip}</span><br>{thumbs_html(d, thumbs)}</td></tr>")
    return (f"<h4 style='margin:14px 0 4px'>{html.escape(title)}</h4>"
            f"<table style='border-collapse:collapse;width:100%;text-align:left'>"
            f"<tr style='border-bottom:1px solid #8886'><th style='padding:6px'>#</th><th style='padding:6px'>score</th>"
            f"<th style='padding:6px'>domain</th><th style='padding:6px'>document</th></tr>{rows}</table>")


class NotebookDemo:
    def __init__(self, retriever: Retriever):
        self.R = retriever

    # ---- results ----
    def show(self, text: str, k: int = 5, gt_idx=None) -> None:
        from IPython.display import HTML, display
        R = self.R
        display(HTML(f"<div style='font-size:15px;margin:8px 0'><b>Question:</b> {html.escape(text)}</div>"))
        display(HTML(results_html("Proposed: MiniLM + CLIP fusion (HNSW)", R.search(text, k), R.docs, R.thumbs, gt_idx)))
        display(HTML(results_html("Baseline: BM25", R.search_bm25(text, k), R.docs, R.thumbs, gt_idx)))

    def show_random(self, domain=None, need_images: bool = False, idx=None, k: int = 5) -> None:
        R = self.R
        if idx is None:
            elig = [i for i, d in enumerate(R.docs)
                    if (domain is None or d["domain"] == domain) and (not need_images or d["img_keys"])]
            if not elig:
                print("no test document matches that filter")
                return
            idx = random.choice(elig)
        d = R.docs[idx]
        print(f"Ground-truth document: [{d['domain']}] {d['title']}   (green row = ground truth)")
        parts = [f"Proposed: {int(R.ranks['Proposed'][idx])}", f"BM25: {int(R.ranks['BM25'][idx])}"]
        if "Zero-shot CLIP" in R.ranks:
            parts.append(f"Zero-shot CLIP: {int(R.ranks['Zero-shot CLIP'][idx])}")
        print(f"Rank of the ground truth -> {' | '.join(parts)}   (pool of {len(R.docs)})")
        self.show(d["query"], k=k, gt_idx=idx)

    def examples(self, n: int = 4) -> None:
        """Ideas for live questions: a few documents per domain, plus ones that have images."""
        for dm in ("wiki", "arxiv", "slide"):
            print(f"--- {dm} ---")
            for d in [x for x in self.R.docs if x["domain"] == dm][:n]:
                print("  *", d["title"][:70], "|", d["query"][:100])
        print("--- with images ---")
        for d in [x for x in self.R.docs if x["img_keys"]][:n]:
            print("  *", d["domain"], d["title"][:60], "|", d["query"][:90])

    # ---- widgets ----
    def ui(self):
        import ipywidgets as widgets
        self.q_box = widgets.Text(placeholder="Type a question…", layout=widgets.Layout(width="60%"))
        self.dom_dd = widgets.Dropdown(options=["any", "wiki", "arxiv", "slide"], value="any", description="Domain:",
                                       layout=widgets.Layout(width="170px"))
        self.img_cb = widgets.Checkbox(value=False, description="only docs with images", indent=False)
        self.b_go = widgets.Button(description="Search", button_style="primary")
        self.b_rnd = widgets.Button(description="Random test question")
        self.out = widgets.Output()
        self.b_go.on_click(self._on_go)
        self.b_rnd.on_click(self._on_random)
        return widgets.VBox([widgets.HBox([self.q_box, self.b_go]),
                             widgets.HBox([self.dom_dd, self.img_cb, self.b_rnd]), self.out])

    def _on_go(self, _=None) -> None:
        with self.out:
            self.out.clear_output(wait=True)
            if self.q_box.value.strip():
                self.show(self.q_box.value.strip())

    def _on_random(self, _=None) -> None:
        with self.out:
            self.out.clear_output(wait=True)
            self.show_random(domain=None if self.dom_dd.value == "any" else self.dom_dd.value,
                             need_images=self.img_cb.value)


def launch(workdir: str | None = None, device: str | None = None, preset: str | None = None,
           show_examples: bool = True) -> NotebookDemo:
    """Load the trained model + index from `workdir` and display the interactive demo."""
    from IPython.display import display
    cfg = resolve_config(workdir, preset, None, device)
    R = Retriever(cfg, pick_device(cfg.device))
    demo = NotebookDemo(R)
    if show_examples:
        demo.examples()
    display(demo.ui())
    return demo
