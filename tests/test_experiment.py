import json

import pytest

from docmmir import cli
from docmmir.config import resolve_config
from docmmir.experiment import rerun


def _build(fake_hf):
    wd = fake_hf / "wd"
    common = ["--workdir", str(wd), "--device", "cpu"]
    for step in (["prepare", "--preset", "tiny"], ["features"], ["train"], ["evaluate"]):
        assert cli.main([*step, *common]) == 0
    return wd


def test_rerun_training_change_leaves_original_untouched(fake_hf, capsys):
    wd = _build(fake_hf)
    before = (wd / "models" / "full.pt").read_bytes()
    orig_alpha = json.loads((wd / "results" / "metrics.json").read_text())["alpha"]
    out = rerun(str(wd), launch_demo=False, device="cpu", epochs=2, alpha0=0.3, lr=0.0005)
    exp = fake_hf / "wd_exp"
    assert out == str(exp) and (exp / "models" / "full.pt").exists()
    assert (wd / "models" / "full.pt").read_bytes() == before           # original model untouched
    assert json.loads((wd / "results" / "metrics.json").read_text())["alpha"] == orig_alpha
    assert "change" in capsys.readouterr().out                          # comparison table printed
    assert json.loads((exp / "results" / "metrics.json").read_text())["alpha"] != orig_alpha


def test_rerun_with_feature_change(fake_hf):
    wd = _build(fake_hf)
    rerun(str(wd), launch_demo=False, device="cpu", features=True, max_chunks=2, epochs=2)


def test_rerun_refuses_to_overwrite_original(fake_hf):
    wd = _build(fake_hf)
    with pytest.raises(SystemExit):
        rerun(str(wd), out=str(wd), launch_demo=False)


def test_bad_values_fail_early_with_clear_message():
    for bad in (["tau=0"], ["alpha0=1.5"], ["lr=-1"], ["batch=1"], ["epochs=abc"], ["nonsense=3"]):
        with pytest.raises(SystemExit):
            resolve_config("x_nonexistent", None, bad, None)
    assert resolve_config("x_nonexistent", None, ["alpha0=0.5", "tau=0.1"], None).alpha0 == 0.5


def test_rerun_without_widget_module_still_succeeds(fake_hf, monkeypatch, capsys):
    import sys
    wd = _build(fake_hf)
    monkeypatch.setitem(sys.modules, "docmmir.notebook_ui", None)    # simulates a checkout without notebook_ui.py
    out = rerun(str(wd), device="cpu", epochs=2)
    assert out == str(fake_hf / "wd_exp")
    assert "notebook_ui not found" in capsys.readouterr().out
