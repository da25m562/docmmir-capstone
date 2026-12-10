"""Safe 'change a parameter and re-run' helper for live demos / vivas.

    from docmmir.experiment import rerun
    demo = rerun("/content/workdir", lr=3e-4, epochs=10)             # training-only change      (~1 min on a T4)
    demo = rerun("/content/workdir", features=True, max_chunks=3)    # text-preparation change   (+ re-encoding)
    demo = rerun("/content/workdir", prepare=True, n_train=3000)     # corpus change             (+ re-streaming)

The original workdir is NEVER modified: everything runs in a copy (default `<workdir>_exp`), the new metrics are
compared with the original ones, and the interactive demo is relaunched on the new model.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

from .cli import main

_SHOW = ["Recall@1", "Recall@5", "Recall@10", "MRR", "nDCG@10"]
_PROPOSED = "Proposed Dual-Encoder + Fusion"


def _metrics(workdir) -> dict:
    return json.loads((Path(workdir) / "results" / "metrics.json").read_text())


def compare(base_dir, new_dir, log=print) -> None:
    b, n = _metrics(base_dir)["main"][_PROPOSED], _metrics(new_dir)["main"][_PROPOSED]
    log(f"\n{'Proposed model':<16}" + "".join(f"{m:>11}" for m in _SHOW))
    log(f"{'original':<16}" + "".join(f"{b[m]:>11.3f}" for m in _SHOW))
    log(f"{'new run':<16}" + "".join(f"{n[m]:>11.3f}" for m in _SHOW))
    log(f"{'change':<16}" + "".join(f"{n[m] - b[m]:>+11.3f}" for m in _SHOW))
    log(f"learned alpha: original {_metrics(base_dir)['alpha']:.3f} -> new {_metrics(new_dir)['alpha']:.3f}")


def rerun(workdir: str, out: str | None = None, features: bool = False, prepare: bool = False,
          launch_demo: bool = True, device: str | None = None, **overrides):
    """Copy `workdir`, apply config overrides, re-run the affected stages, compare, and (optionally) relaunch the demo.

    Which flag do I need?  (any config key can be passed as a keyword)
      training only      epochs, lr, batch, tau, alpha0, seed                  -> no flag
      text preparation   chunk_words, max_chunks                               -> features=True
      corpus             n_train, n_val, n_test, max_images, max_stream_sec,
                         min_test_img_docs                                     -> prepare=True
    """
    src = Path(workdir)
    if not (src / "models" / "full.pt").exists():
        raise SystemExit(f"{src} has no trained model - run the full pipeline first")
    dst = Path(out) if out else src.with_name(src.name + "_exp")
    if dst.resolve() == src.resolve():
        raise SystemExit("refusing to overwrite the original workdir; choose another `out`")
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
    sets = [x for k, v in overrides.items() for x in ("--set", f"{k}={v}")]
    dev = ["--device", device] if device else []
    base = ["--workdir", str(dst), *sets, *dev]
    if prepare:
        main(["prepare", *base])
    if prepare or features:
        main(["features", *base])
    main(["train", *base])
    main(["evaluate", *base])
    compare(src, dst)
    if not launch_demo:
        return str(dst)
    try:
        from .notebook_ui import launch
    except ImportError:   # older checkouts without the widget UI: still succeed, hand back the new workdir
        print(f"\n[note] docmmir.notebook_ui not found - update the repo to get the widget demo. "
              f"Start the text demo with:  main(['demo', '--workdir', '{dst}'])")
        return str(dst)
    return launch(str(dst), device=device)
