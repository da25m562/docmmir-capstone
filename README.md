# DocMMIR Capstone: Question-Grounded Multimodal Document Ranking

Given a natural-language question, rank multimodal documents (text + images) by relevance.
Dataset: **DocMMIR** (EMNLP 2025 Findings, arXiv:2505.19312).

**Method.** Frozen encoders + a small trainable fusion layer:

```
document text   -> MiniLM-L6-v2 (384-d) per chunk -> mean pool 
document images -> CLIP ViT-B/32 (512-d) per image -> mean pool -> Linear 512→384 
question        -> MiniLM-L6-v2 (384-d) 
ranking         -> cosine similarity 
training        -> symmetric InfoNCE with in-batch negatives on cached frozen features
```

Only the fusion layer (~0.34M parameters) is trained. Encoder outputs are computed once and cached.

## Dataset facts used by this code

* 488,467 documents (train 450,079 / valid 19,184 / test 19,204) in three domains: Wikipedia, arXiv, slides.
* The "537" average in the paper is a **token** count per document (cl100k_base), not a segment count. Documents are lists of text blocks.
* Text and metadata are small Parquet files (~0.5 GB). **Images are one 802 GB `image.tar.gz` split into 94 parts**; the parts form a single gzip stream and cannot be extracted independently.
* The official **`DocMMIR_sample`** repo has 35,399 documents (train Parquet only) and a 19-part (~59.6 GB) image archive.
  The multimodal experiment uses it, because every image of its documents is in that archive.
* Queries start with `Q:`; the code strips it.

## Repository structure

```
docmmir/         core.py · tar_stream.py · encoders.py · fusion.py · serve.py
scripts/         01_download · 02_embed_text · 03_embed_images · 04_run_experiment · 05_export_bundle · 06_report_assets.py · infer
tests/           test_core.py 
bundle/          inference bundle used by the Docker image 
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

If `03_embed_images.py` is interrupted, re-run it: embedded images are skipped, but the download restarts at part 00 unless `--keep-parts` was used.


## Outputs (in `$DOCMMIR_HOME/artifacts`)

* `results_A_overall.csv`, `results_A_by_domain.csv`, `results_B_*.csv`: metrics for every system
* `errors_B_worst200.csv`: hardest test queries for error analysis, with the text-only rank next to the fused rank
* `model_*.pt`: trained fusion layers
* `text_*.npz`, `img_emb_sample.npz`: cached frozen-encoder features


## Python use

```python
from docmmir.serve import Retriever
r = Retriever("bundle", backend="exact")      # or "chroma"
for hit in r.search("What is the role of attention in transformers?", k=5):
    print(hit["rank"], hit["domain"], hit["title"], hit["score"])
```

## Results

| System | Recall@10 | MRR | nDCG@10 |
|---|---|---|---|
| Zero-shot CLIP | 0.11 | 0.06 | 0.07 |
| BM25 | 0.52 | 0.32 | 0.36 | 
| Proposed full model | 0.63 | 0.43 | 0.47 | 
| Trained text-only | 0.55 | 0.35 | 0.39 | 
| Trained image-only | 0.11 | 0.05 | 0.06 | 

## Reference

*DocMMIR: A Framework for Document Multi-modal Information Retrieval*, Findings of EMNLP 2025 (arXiv:2505.19312).
