"""End-to-end test of the bundle builders and the inference CLI with a fake query encoder (no internet, no GPU)."""
import io
import json
import os
import runpy
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def _env(home: Path) -> dict:
    env = dict(os.environ, DOCMMIR_HOME=str(home), PYTHONPATH=str(ROOT))
    return env


def _make_sample_home(home: Path, n: int = 120):
    art = home / "artifacts"
    art.mkdir(parents=True)
    ids = [f"doc{i}" for i in range(n)]
    pd.DataFrame({"id": ids, "title": [f"Title {i}" for i in range(n)], "domain": ["wiki"] * n}).to_parquet(art / "sample_docs.parquet")
    rng = np.random.default_rng(0)
    T = rng.normal(size=(n, 384)).astype("float32")
    np.savez(art / "text_sample.npz", ids=np.array(ids), T=T, Q=T.copy())
    return T / np.linalg.norm(T, axis=1, keepdims=True)


def test_text_bundle_and_inference_cli(tmp_path, monkeypatch, capsys):
    home = tmp_path / "home"
    T = _make_sample_home(home)
    bundle = tmp_path / "bundle"
    subprocess.run([sys.executable, str(ROOT / "scripts" / "export_text_bundle.py"), "--out", str(bundle)],
                   check=True, env=_env(home), cwd=ROOT)
    for f in ("doc_vectors.npy", "meta.json", "query_proj.npz"):
        assert (bundle / f).exists()

    import docmmir.serve as serve

    monkeypatch.setattr(serve, "_default_encoder", lambda: (lambda strings: np.stack([T[7] for _ in strings])))
    script = str(ROOT / "scripts" / "infer.py")

    monkeypatch.setattr(sys, "argv", ["infer.py", "--bundle", str(bundle), "--query", "Q: anything", "--top-k", "3"])
    runpy.run_path(script, run_name="__main__")
    out = capsys.readouterr().out
    assert "1. [wiki] Title 7" in out

    monkeypatch.setattr(sys, "argv", ["infer.py", "--bundle", str(bundle), "--queries-file", "-", "--json", "--top-k", "2"])
    monkeypatch.setattr(sys, "stdin", io.StringIO("first question\nsecond question\n"))
    runpy.run_path(script, run_name="__main__")
    lines = [json.loads(l) for l in capsys.readouterr().out.strip().splitlines()]
    assert len(lines) == 2 and lines[0]["results"][0]["doc_id"] == "doc7" and len(lines[0]["results"]) == 2

    outfile = tmp_path / "ranked.jsonl"
    monkeypatch.setattr(sys, "argv", ["infer.py", "--bundle", str(bundle), "--query", "x", "--out", str(outfile), "--top-k", "4"])
    runpy.run_path(script, run_name="__main__")
    assert len(json.loads(outfile.read_text().splitlines()[0])["results"]) == 4


def test_build_bundle_dry_run_prints_the_pipeline(tmp_path):
    for mode, expected in (("full", ["01_download.py --skip-main", "02_embed_text.py --source sample", "03_embed_images.py --parts 19",
                                     "04_run_experiment.py --experiment B --quick", "05_export_bundle.py --out bundle"]),
                           ("text", ["02_embed_text.py --source sample", "export_text_bundle.py --out bundle"])):
        res = subprocess.run([sys.executable, str(ROOT / "scripts" / "build_bundle.py"), "--mode", mode, "--dry-run"],
                             capture_output=True, text=True, env=_env(tmp_path / mode), cwd=ROOT)
        assert res.returncode == 0, res.stderr
        for cmd in expected:
            assert cmd in res.stdout, (mode, cmd, res.stdout)