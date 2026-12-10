"""Notebook UI: HTML rendering, widget construction and button handlers (works outside a kernel)."""
import pytest

from docmmir import cli
from docmmir.config import resolve_config
from docmmir.notebook_ui import NotebookDemo, results_html
from docmmir.retrieval import Retriever


@pytest.fixture()
def built(fake_hf):
    wd = fake_hf / "wd"
    common = ["--workdir", str(wd), "--device", "cpu"]
    for step in (["prepare", "--preset", "tiny"], ["features"], ["train"]):
        assert cli.main([*step, *common]) == 0
    cfg = resolve_config(str(wd), None, None, "cpu")
    return Retriever(cfg, "cpu")


def test_results_html_has_thumbnails_and_ground_truth_highlight(built):
    R = built
    i_img = next(i for i, d in enumerate(R.docs) if d["img_keys"])
    h = results_html("T", [(i_img, 0.5), (0, 0.4)], R.docs, R.thumbs, gt_idx=i_img)
    assert "<img src=\"data:image/jpeg;base64," in h
    assert h.count("rgba(46,160,67,.22)") == 1                    # only the ground-truth row is highlighted
    assert "<script" not in results_html("<b>x</b>", [(0, 0.1)], [{"text": "<script>", "domain": "d", "title": "t",
                                                                      "img_keys": []}], {})   # HTML is escaped


def test_notebook_demo_flow(built, capsys):
    pytest.importorskip("ipywidgets")
    D = NotebookDemo(built)
    D.examples()
    D.show_random(domain="wiki")
    out = capsys.readouterr().out
    assert "Ground-truth document: [wiki]" in out and "Zero-shot CLIP:" in out and "BM25:" in out
    D.show_random(need_images=True)
    assert "Ground-truth document" in capsys.readouterr().out
    D.show_random(domain="nonexistent")
    assert "no test document matches" in capsys.readouterr().out
    w = D.ui()
    assert w is not None
    D.q_box.value = built.docs[3]["query"]
    D._on_go()
    D.dom_dd.value = "slide"
    D.img_cb.value = True
    D._on_random()
