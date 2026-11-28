# DocMMIR Capstone: Question-Grounded Multimodal Document Ranking

Given a natural-language question, rank multimodal documents (text + images) by relevance.
Dataset: **DocMMIR** (EMNLP 2025 Findings, arXiv:2505.19312).

**Method.** Frozen encoders + a small trainable fusion layer:

```
document text   -> MiniLM-L6-v2 (384-d) per chunk -> mean pool ──────────────┐
document images -> CLIP ViT-B/32 (512-d) per image -> mean pool -> Linear 512→384 ─┤
                                                     fused = norm(a·text + (1-a)·image)  (documents without images: text only)
question        -> MiniLM-L6-v2 (384-d) -> text projection (identity-initialised)
ranking         -> cosine similarity (exact search, or a Chroma HNSW index)
training        -> symmetric InfoNCE with in-batch negatives on cached frozen features
                   (ablation: SigLIP-style sigmoid-BCE)
```

Only the fusion layer (~0.34M parameters) is trained. Encoder outputs are computed once and cached.

## Dataset facts used by this code

* 488,467 documents (train 450,079 / valid 19,184 / test 19,204) in three domains: Wikipedia, arXiv, slides.
* The "537" average in the paper is a **token** count per document (cl100k_base), not a segment count. Documents are lists of text blocks.
* Text and metadata are small Parquet files (~0.5 GB). **Images are one 802 GB `image.tar.gz` split into 94 parts**; the parts form a single gzip stream and cannot be extracted independently.
* The official **`DocMMIR_sample`** repo has 35,399 documents (train Parquet only) and a 19-part (~59.6 GB) image archive.
  The multimodal experiment uses it, because every image of its documents is in that archive.
* Queries start with `Q:`; the code strips it.

## Experiments

| | Data | Candidate pool | Systems |
|---|---|---|---|
| **A** (text only) | official splits; train/valid are domain-stratified subsets | all 19,204 test documents | BM25, frozen MiniLM, trained text-only |
| **B** (multimodal) | `DocMMIR_sample`, domain-stratified 80/10/10 split | all sample documents (test queries are ranked against the whole collection) | BM25, zero-shot CLIP, frozen MiniLM, trained text-only, trained text+image (learned α), fixed-α sweep, BCE ablation |

Metrics: Recall@{1,5,10,100}, MRR, MRR@10, nDCG@{10,100} (one relevant document per query), with bootstrap 95% CIs and per-domain breakdowns.

**Scores are not comparable with the paper's table:** the paper ranks every query against the full 488K-document collection and fine-tunes CLIP ViT-L/14 end to end; this project uses smaller pools and frozen encoders.

## Repository structure

```
docmmir/         core.py (data, metrics, BM25) · tar_stream.py (archive streaming) · encoders.py · fusion.py · serve.py
scripts/         01_download · 02_embed_text · 03_embed_images · 04_run_experiment · 05_export_bundle · infer
tests/           test_core.py (no GPU, no internet)
bundle/          inference bundle used by the Docker image (created by 05_export_bundle.py)
Dockerfile       CPU inference image
```

## Resource requirements

| Stage | Needs |
|---|---|
| Unit tests | any CPU |
| 01 download | ~0.5 GB disk, internet |
| 02 embed text | CPU works; a GPU (e.g. Colab T4) is much faster; 8 GB+ RAM |
| 03 embed images | reads ~59.6 GB over the network; ~4 GB transient disk (or ~60 GB with `--keep-parts`); a GPU is strongly recommended |
| 04 training | seconds to minutes per epoch (cached features, CPU is fine) |
| Docker image | CPU only, ~2 GB image |

Runtimes depend heavily on your network and hardware; run the smoke test first and extrapolate.

## Setup

```bash
git clone https://github.com/da25m562/docmmir-capstone.git
cd docmmir-capstone
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install torch                                        # or the command from pytorch.org for your GPU
pip install -r requirements.txt
pip install -e .
python -m pytest -q                                      # all tests should pass
```

Optional environment variables:

| Variable | Default | Meaning |
|---|---|---|
| `DOCMMIR_HOME` | `workdir` | where cached features, models and results are written |
| `DOCMMIR_DATA` | `$DOCMMIR_HOME/data` | where the Parquet files go |
| `DOCMMIR_TMP` | system temp dir | where archive parts are held temporarily (keep on local disk) |

**Google Colab:** run `!git clone ...`, `!pip install -q -r requirements.txt && pip install -q -e .`, mount Drive, then
`%env DOCMMIR_HOME=/content/drive/MyDrive/DocMMIR` and `%env DOCMMIR_DATA=/content/data`, so cached features survive a runtime reset while the large files stay on local disk.

## Smoke test (a few minutes)

```bash
python scripts/01_download.py
python scripts/02_embed_text.py --source main --limit 200
python scripts/04_run_experiment.py --experiment A --epochs 2
```

## Full pipeline

```bash
python scripts/01_download.py                        # Parquet files only
python scripts/02_embed_text.py --source main        # Experiment A features (resumable)
python scripts/04_run_experiment.py --experiment A

python scripts/02_embed_text.py --source sample      # Experiment B text features + 80/10/10 split
python scripts/03_embed_images.py                    # streams the 19-part image archive once
python scripts/04_run_experiment.py --experiment B   # add --quick to skip the α sweep and BCE
python scripts/05_export_bundle.py                   # writes bundle/ for the Docker image
```

If `03_embed_images.py` is interrupted, re-run it: embedded images are skipped, but the download restarts at part 00 (a gzip stream cannot resume mid-way) unless `--keep-parts` was used.

Important flags: `--train WIKI ARXIV SLIDE` / `--valid ...` (subset sizes for experiment A), `--epochs`, `--lr`, `--tau`, `--bs`, `--max-imgs` (images embedded per document, default 8).

## Outputs (in `$DOCMMIR_HOME/artifacts`)

* `results_A_overall.csv`, `results_A_by_domain.csv`, `results_B_*.csv`: metrics for every system
* `errors_B_worst200.csv`: hardest test queries for error analysis, with the text-only rank next to the fused rank
* `model_*.pt`: trained fusion layers
* `text_*.npz`, `img_emb_sample.npz`: cached frozen-encoder features

## Docker inference

```bash
docker build -t docmmir-infer .
docker run --rm docmmir-infer --query "How does self-attention work?" --top-k 5
docker run --rm -v "$PWD:/data" docmmir-infer --queries-file /data/questions.txt --out /data/ranked.jsonl --backend chroma
```

The image contains the query encoder (MiniLM) and the precomputed fused document vectors (`bundle/`); it needs no network and no API keys. Document embeddings are computed once, offline; only the question is encoded at query time.

## Python use

```python
from docmmir.serve import Retriever
r = Retriever("bundle", backend="exact")      # or "chroma"
for hit in r.search("What is the role of attention in transformers?", k=5):
    print(hit["rank"], hit["domain"], hit["title"], hit["score"])
```

## Design decisions and limitations (state these in the report)

* Documents are chunked into ≤180-word pieces (≤8 per document) because MiniLM reads ≤256 word-pieces; very long slide decks are truncated.
* At most 8 images per document (evenly spaced) are embedded.
* Experiment A trains on a domain-stratified subset of the training split; experiment B uses the official 35k-document sample with a self-made split, so its numbers are not on the official test split.
* Exact search is used for all reported numbers; Chroma's HNSW index is approximate (checked against exact search in the tests).
* Frozen CLIP ViT-B/32 zero-shot is expected to be weak on this benchmark (the paper reports near-zero for ViT-B/32).

## Results

Fill from `results_*_overall.csv` after running the pipeline.

| System | Recall@1 | Recall@5 | Recall@10 | MRR | MRR@10 | nDCG@10 |
|---|---|---|---|---|---|---|
| BM25 | | | | | | |
| Zero-shot CLIP B/32 | | | | | | |
| Frozen MiniLM | | | | | | |
| Trained text-only | | | | | | |
| Trained text+image | | | | | | |

## Reference

Li et al., *DocMMIR: A Framework for Document Multi-modal Information Retrieval*, Findings of EMNLP 2025 (arXiv:2505.19312).