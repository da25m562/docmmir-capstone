"""Rank documents for natural-language questions.

  python scripts/infer.py --query "How does X work?" --top-k 10
  python scripts/infer.py --queries-file questions.txt --out ranked.jsonl --backend chroma
  echo "What is attention?" | python scripts/infer.py --queries-file - --json
"""
import argparse
import json
import sys

from docmmir.serve import Retriever

ap = argparse.ArgumentParser()
ap.add_argument("--bundle", default="bundle")
ap.add_argument("--query")
ap.add_argument("--queries-file", help="text file, one question per line ('-' reads standard input)")
ap.add_argument("--out", help="write JSON lines here instead of printing")
ap.add_argument("--json", action="store_true", help="print one JSON object per question on standard output")
ap.add_argument("--top-k", type=int, default=10)
ap.add_argument("--backend", choices=["exact", "chroma"], default="exact")
args = ap.parse_args()

if args.query:
    qs = [args.query]
elif args.queries_file:
    src = sys.stdin if args.queries_file == "-" else open(args.queries_file, encoding="utf-8")
    qs = [l.strip() for l in src if l.strip()]
else:
    sys.exit("give --query or --queries-file")

retriever = Retriever(args.bundle, backend=args.backend)
sink = open(args.out, "w", encoding="utf-8") if args.out else None
for q in qs:
    hits = retriever.search(q, args.top_k)
    record = json.dumps({"query": q, "results": hits})
    if sink:
        sink.write(record + "\n")
    elif args.json:
        print(record, flush=True)
    else:
        print(f"\nQ: {q}")
        for h in hits:
            print(f"{h['rank']:>3}. [{h['domain']}] {h['title']}  (id={h['doc_id']}, score={h['score']})")
if sink:
    sink.close()
    print(f"wrote {len(qs)} ranked lists to {args.out}")