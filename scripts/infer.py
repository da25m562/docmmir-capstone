"""Rank documents for natural-language questions.

  python scripts/infer.py --bundle bundle --query "How does X work?" --top-k 10
  python scripts/infer.py --bundle bundle --queries-file questions.txt --out ranked.jsonl --backend chroma
"""
import argparse
import json
import sys

from docmmir.serve import Retriever

ap = argparse.ArgumentParser()
ap.add_argument("--bundle", default="bundle")
ap.add_argument("--query")
ap.add_argument("--queries-file", help="text file, one question per line")
ap.add_argument("--out", help="write JSON lines here instead of printing")
ap.add_argument("--top-k", type=int, default=10)
ap.add_argument("--backend", choices=["exact", "chroma"], default="exact")
args = ap.parse_args()

if not args.query and not args.queries_file:
    sys.exit("give --query or --queries-file")
qs = [args.query] if args.query else [l.strip() for l in open(args.queries_file, encoding="utf-8") if l.strip()]
retriever = Retriever(args.bundle, backend=args.backend)
sink = open(args.out, "w", encoding="utf-8") if args.out else None
for q in qs:
    hits = retriever.search(q, args.top_k)
    if sink:
        sink.write(json.dumps({"query": q, "results": hits}) + "\n")
    else:
        print(f"\nQ: {q}")
        for h in hits:
            print(f"{h['rank']:>3}. [{h['domain']}] {h['title']}  (id={h['doc_id']}, score={h['score']})")
if sink:
    sink.close()
    print(f"wrote {len(qs)} ranked lists to {args.out}")