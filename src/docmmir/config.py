"""Configuration, presets and workdir layout."""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path


@dataclass
class Config:
    repo: str = "Lord-Jim/DocMMIR"
    archive_part: str = "archives/image.tar.gz.part00"   # only this archive part is streamed
    workdir: str = field(default_factory=lambda: os.environ.get("DOCMMIR_WORKDIR", "workdir"))
    # --- corpus ---
    max_images: int = 4000          # stop streaming after this many images ...
    max_stream_sec: int = 240       # ... or after this many seconds
    n_train: int = 6000             # random text-only documents per split (docs with images are added on top)
    n_val: int = 800
    n_test: int = 2000
    domain_mix: dict = field(default_factory=lambda: {"wiki": 0.5, "arxiv": 0.25, "slide": 0.25})
    min_test_img_docs: int = 150    # if fewer official test docs have images, hold out some matched train docs
    # --- text preparation ---
    chunk_words: int = 180          # report: consecutive chunks of at most 180 words
    max_chunks: int = 6             # demo cap on chunks per document (0 = all chunks)
    # --- training ---
    tau: float = 0.05
    epochs: int = 30
    batch: int = 256
    lr: float = 1e-3
    alpha0: float = 0.8             # initial text share of the fusion weight, alpha = sigmoid(theta)
    seed: int = 42
    device: str = "auto"
    encode_batch: int = 128

    def path(self, *parts: str) -> Path:
        return Path(self.workdir).joinpath(*parts)

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)

    @classmethod
    def from_dict(cls, d: dict) -> "Config":
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})


PRESETS = {
    # default: same sizes as the original notebook demo (about 8.8k documents + docs that have images)
    "medium": {},
    "t4": {},
    # CPU laptop: ~2.5x fewer documents, lower chunk cap, fewer images
    "laptop": dict(max_images=1500, max_stream_sec=120, n_train=2500, n_val=300, n_test=800,
                   min_test_img_docs=60, max_chunks=4),
    # smoke test / CI
    "tiny": dict(max_images=300, max_stream_sec=60, n_train=500, n_val=100, n_test=160,
                 min_test_img_docs=10, epochs=6, batch=64),
}


def save_config(cfg: Config) -> None:
    cfg.path().mkdir(parents=True, exist_ok=True)
    cfg.path("config.json").write_text(cfg.to_json())


def apply_overrides(cfg: Config, sets: list[str] | None) -> Config:
    for item in sets or []:
        if "=" not in item:
            raise SystemExit(f"--set expects KEY=VALUE, got {item!r}")
        k, v = item.split("=", 1)
        if k not in {f.name for f in fields(Config)} or k == "domain_mix":
            raise SystemExit(f"unknown or unsupported config key: {k}")
        cur = getattr(cfg, k)
        try:
            setattr(cfg, k, type(cur)(json.loads(v)) if isinstance(cur, (int, float)) else v)
        except (ValueError, TypeError):
            raise SystemExit(f"bad value for {k}: {v!r} (expected {type(cur).__name__})")
    return cfg


def validate(cfg: Config) -> Config:
    """Fail early (with a clear message) instead of crashing or silently producing NaNs mid-run."""
    problems = []
    if not cfg.tau > 0: problems.append("tau must be > 0")
    if not 0 < cfg.alpha0 < 1: problems.append("alpha0 must be strictly between 0 and 1")
    if not cfg.lr > 0: problems.append("lr must be > 0")
    if cfg.batch < 2: problems.append("batch must be >= 2")
    if cfg.epochs < 0: problems.append("epochs must be >= 0")
    if cfg.chunk_words < 1: problems.append("chunk_words must be >= 1")
    if cfg.max_chunks < 0: problems.append("max_chunks must be >= 0 (0 = all chunks)")
    if problems:
        raise SystemExit("invalid configuration: " + "; ".join(problems))
    return cfg


def resolve_config(workdir=None, preset=None, sets=None, device=None) -> Config:
    """Precedence: --set > --preset > workdir/config.json (written by `prepare`) > defaults."""
    base = Config()
    if workdir:
        base.workdir = workdir
    if preset is None:
        p = Path(base.workdir) / "config.json"
        if p.exists():
            d = json.loads(p.read_text())
            d["workdir"] = base.workdir
            base = Config.from_dict(d)
    else:
        if preset not in PRESETS:
            raise SystemExit(f"unknown preset {preset!r}; choose from {sorted(PRESETS)}")
        for k, v in PRESETS[preset].items():
            setattr(base, k, v)
    if device:
        base.device = device
    return validate(apply_overrides(base, sets))
