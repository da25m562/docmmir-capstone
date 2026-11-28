FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 HF_HOME=/opt/hf PYTHONPATH=/app ANONYMIZED_TELEMETRY=False
WORKDIR /app

# CPU-only PyTorch keeps the image small
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements-infer.txt .
RUN pip install -r requirements-infer.txt

# bake the query encoder into the image so it runs offline
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')"
ENV HF_HUB_OFFLINE=1

COPY docmmir ./docmmir
COPY scripts/infer.py ./scripts/infer.py
COPY bundle ./bundle

ENTRYPOINT ["python", "scripts/infer.py"]
CMD ["--bundle", "bundle", "--query", "How does self-attention work?", "--top-k", "5"]