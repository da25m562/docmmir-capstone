"""Generate LaTeX tables, figures and error-analysis material for the report from the experiment outputs.

  python scripts/06_report_assets.py                 # uses results from experiments A and/or B
  python scripts/06_report_assets.py --chroma-check  # also compare the Chroma ANN index with exact search
Writes <out>/tables/*.tex, <out>/figures/*.pdf and <out>/*.csv  (copy the folder next to your report.tex).
"""
import argparse
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from docmmir.core import ART, doc_texts, metrics_from_ranks, queries

TEXT = "Trained text-only (InfoNCE)"
FULL = "Trained text+image, learned alpha (InfoNCE)"
FROZEN = "Frozen MiniLM (no training)"
BM25 = "BM25"
CLIP0 = "Zero-shot CLIP ViT-B/32"
COLS = [("Recall@1", "R@1"), ("Recall@5", "R@5"), ("Recall@10", "R@10"), ("MRR", "MRR"), ("nDCG@10", "nDCG@10")]
MAX_WORDS = 8 * 180            # text beyond this is cut by the chunking in docmmir.core.chunk_text


# ----------------------------------------------------------------------------- LaTeX helpers
def tex_text(s: str, limit: int | None = None) -> str:
    """Escape free text (titles, queries) for LaTeX; non-ASCII characters are dropped."""
    s = " ".join(str(s).split()).encode("ascii", "ignore").decode()
    if limit and len(s) > limit:
        s = s[:limit].rsplit(" ", 1)[0] + " ..."
    table = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
             "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
    return "".join(table.get(c, c) for c in s)


def tex_name(s: str) -> str:
    return tex_text(s).replace("alpha", r"$\alpha$")


def wrap_table(body: list[str], colspec: str, caption: str, label: str) -> str:
    return "\n".join([r"\begin{table}[h]", r"\centering", r"\small", r"\begin{tabular}{" + colspec + "}", r"\hline", *body,
                      r"\hline", r"\end{tabular}", rf"\caption{{{caption}}}", rf"\label{{{label}}}", r"\end{table}"])


def metric_table(df: pd.DataFrame, rows: list[str], caption: str, label: str) -> str:
    sub = df.set_index("system").loc[[r for r in rows if r in set(df["system"])]]
    best = {c: sub[c].max() for c, _ in COLS}
    body = ["Method & " + " & ".join(h for _, h in COLS) + r" \\", r"\hline"]
    for name, row in sub.iterrows():
        cells = [(r"\textbf{%.4f}" if row[c] == best[c] else "%.4f") % row[c] for c, _ in COLS]
        body.append(tex_name(name) + " & " + " & ".join(cells) + r" \\")
    return wrap_table(body, "p{5.6cm}" + "c" * len(COLS), caption, label)


def domain_table(bd: pd.DataFrame, rows: list[str], metric: str, caption: str, label: str) -> str:
    piv = bd.pivot(index="system", columns="domain", values=metric)
    n = bd.drop_duplicates("domain").set_index("domain")["n_queries"]
    body = ["Method & " + " & ".join(f"{tex_text(d)} (n={n[d]})" for d in piv.columns) + r" \\", r"\hline"]
    for r in rows:
        if r in piv.index:
            body.append(tex_name(r) + " & " + " & ".join("%.4f" % v for v in piv.loc[r]) + r" \\")
    return wrap_table(body, "p{5.2cm}" + "c" * len(piv.columns), caption, label)


def write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + "\n", encoding="utf-8")
    print("wrote", path)


# ----------------------------------------------------------------------------- analyses
def dataset_stats(df: pd.DataFrame, caption: str, label: str) -> str:
    words = np.array([len(t.split()) for t in doc_texts(df)])
    d = pd.DataFrame({"domain": df["domain"].values, "words": words,
                      "chunks": np.minimum(np.ceil(np.maximum(words, 1) / 180), 8),
                      "trunc": 100.0 * (words > MAX_WORDS), "qwords": [len(q.split()) for q in queries(df)]})
    has_img = "images" in df.columns
    if has_img:
        d["images"] = df["images"].map(len).values
    body = ["Domain & \\#docs & words/doc & chunks/doc & \\% truncated & query words" + (" & images/doc" if has_img else "") + r" \\",
            r"\hline"]
    groups = list(d.groupby("domain")) + [("All", d)]
    for name, g in groups:
        cells = [f"{len(g):,}".replace(",", "{,}"), f"{g.words.mean():.0f}", f"{g.chunks.mean():.2f}",
                 f"{g.trunc.mean():.1f}", f"{g.qwords.mean():.1f}"] + ([f"{g.images.mean():.1f}"] if has_img else [])
        body.append(tex_text(name) + " & " + " & ".join(cells) + r" \\")
    return wrap_table(body, "l" + "c" * (6 if has_img else 5), caption, label)


def paired_ci(a: np.ndarray, b: np.ndarray, n: int = 1000, seed: int = 0):
    """Paired bootstrap of the MRR difference mean(1/a) - mean(1/b)."""
    diff = 1.0 / a - 1.0 / b
    rng = np.random.default_rng(seed)
    boot = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(n)]
    return diff.mean(), np.percentile(boot, [2.5, 97.5])


def paired_table(R: dict, caption: str, label: str) -> str:
    pairs = [(FULL, TEXT), (FULL, FROZEN), (TEXT, FROZEN), (FULL, BM25)]
    body = [r"Comparison (A vs.\ B) & $\Delta$MRR (A$-$B) & 95\% CI & CI excludes 0 \\", r"\hline"]
    for a, b in pairs:
        if a in R and b in R:
            dlt, (lo, hi) = paired_ci(R[a], R[b])
            body.append(f"{tex_name(a)} vs.\\ {tex_name(b)} & {dlt:+.4f} & [{lo:+.4f}, {hi:+.4f}] & {'yes' if lo > 0 or hi < 0 else 'no'} \\\\")
    return wrap_table(body, "p{7.0cm}ccc", caption, label)


def figures(R: dict, overall: pd.DataFrame, fig_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir.mkdir(parents=True, exist_ok=True)
    systems = [s for s in (BM25, CLIP0, FROZEN, TEXT, FULL) if s in R]
    buckets = [("rank 1", 1, 1), ("2-5", 2, 5), ("6-10", 6, 10), ("11-100", 11, 100), (">100", 101, 10**9)]
    fig, ax = plt.subplots(figsize=(7, 0.55 * len(systems) + 1.2))
    left = np.zeros(len(systems))
    for lab, lo, hi in buckets:
        frac = np.array([((R[s] >= lo) & (R[s] <= hi)).mean() for s in systems])
        ax.barh(range(len(systems)), frac, left=left, label=lab)
        left += frac
    ax.set_yticks(range(len(systems)))
    ax.set_yticklabels([s.replace("Trained ", "").replace(" (InfoNCE)", "") for s in systems], fontsize=8)
    ax.set_xlabel("fraction of test queries")
    ax.legend(ncol=5, fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(fig_dir / "fig_rank_buckets.pdf")
    plt.close(fig)

    fixed = overall[overall["system"].str.contains("fixed alpha=")].copy()
    if len(fixed):
        fixed["alpha"] = fixed["system"].str.extract(r"alpha=([0-9.]+)")[0].astype(float)
        fixed = fixed.sort_values("alpha")
        fig, ax = plt.subplots(figsize=(5, 3.2))
        ax.plot(fixed["alpha"], fixed["MRR@10"], "o-", label="fixed $\\alpha$")
        for name, style in ((FULL, "--"), (TEXT, ":")):
            row = overall[overall["system"] == name]
            if len(row):
                ax.axhline(float(row["MRR@10"].iloc[0]), linestyle=style, color="gray",
                           label="learned $\\alpha$" if name == FULL else "text-only")
        ax.set_xlabel("text weight $\\alpha$ (0 = image only)")
        ax.set_ylabel("MRR@10")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(fig_dir / "fig_alpha_sweep.pdf")
        plt.close(fig)


def case_block(i: int, kind: str, row: pd.Series, top: list[str]) -> str:
    tops = "; ".join(f"({k + 1}) {tex_text(t, 70)}" for k, t in enumerate(top))
    return (rf"\paragraph{{{kind} {i} ({tex_text(row['domain'])}, rank {int(row['rank'])}).}} "
            rf"\emph{{Question:}} {tex_text(row['query'], 260)}\\" + "\n"
            rf"\emph{{Ground truth:}} {tex_text(row['title'], 90)} ({tex_text(row['domain'])})\\" + "\n"
            rf"\emph{{Top-ranked:}} {tops}\\" + "\n")


def error_analysis(S: pd.DataFrame, E, R: dict, tab: Path, out: Path, per_domain: int, seed: int = 0) -> None:
    test = S[S["split"] == "test"].reset_index(drop=True)
    q, d, gold = E["q"], E["d"], E["gold"]
    r_full, r_text = R[FULL], R[TEXT]
    pool_titles, pool_dom = S["title"].astype(str).values, S["domain"].astype(str).values
    words = np.array([len(t.split()) for t in doc_texts(S)])
    n_img = S["images"].map(len).values

    def topk(i, k=3):
        s = d @ q[i]
        idx = np.argpartition(-s, k)[:k]
        return idx[np.argsort(-s[idx])]

    fails = np.where(r_full > 10)[0]
    top1 = np.array([topk(i, 1)[0] for i in fails]) if len(fails) else np.array([], dtype=int)
    rows = []
    for i, t1 in zip(fails, top1):
        g = gold[i]
        if words[g] > MAX_WORDS:
            cat = f"gold text truncated (>{MAX_WORDS} words)"
        elif pool_dom[t1] != pool_dom[g]:
            cat = "cross-domain confusion"
        elif words[g] < 100:
            cat = "very short document (<100 words)"
        else:
            cat = "same-domain confusion"
        rows.append({"test_idx": i, "domain": pool_dom[g], "rank": int(r_full[i]), "category": cat, "gold_no_images": n_img[g] == 0})
    fdf = pd.DataFrame(rows)
    if len(fdf):
        order = [c for c in fdf["category"].value_counts().index]
        body = [r"Failure category (rank $>$ 10) & queries & share \\", r"\hline"]
        for c in order:
            body.append(f"{tex_text(c)} & {(fdf.category == c).sum()} & {100 * (fdf.category == c).mean():.1f}\\% \\\\")
        body.append(r"\hline")
        body.append(f"All failures & {len(fdf)} & 100\\% \\\\")
        body.append(f"\\quad of which the gold document has no images & {int(fdf.gold_no_images.sum())} & {100 * fdf.gold_no_images.mean():.1f}\\% \\\\")
        write(tab / "error_categories.tex", wrap_table(
            body, "p{8cm}cc", f"Failure categories of the full model on the {len(test)} test queries (rank $>$ 10). "
            "Categories are assigned automatically in the order listed in the text.", "tab:errcat"))

    rng = np.random.default_rng(seed)
    cases, blocks = [], []
    for dom in sorted(set(fdf["domain"])) if len(fdf) else []:
        sel = fdf[fdf.domain == dom]
        for _, r in sel.iloc[rng.permutation(len(sel))[:per_domain]].iterrows():
            i = int(r["test_idx"])
            row = pd.Series({"domain": dom, "rank": r["rank"], "query": queries(test.iloc[[i]])[0], "title": pool_titles[gold[i]]})
            top = [pool_titles[j] for j in topk(i)]
            blocks.append(case_block(len(blocks) + 1, "Failure case", row, top) +
                          rf"\emph{{Automatic category:}} {tex_text(r['category'])}.\\" + "\n" +
                          r"\emph{Likely reason:} \TODO{write the reason after reading the document}." + "\n")
            cases.append({**row.to_dict(), "category": r["category"], "top3": " | ".join(top), "reason": ""})
    write(tab / "error_cases.tex", "\n".join(blocks) if blocks else "% no failures found")
    pd.DataFrame(cases).to_csv(out / "error_cases.csv", index=False)

    # successes and cases where the images changed the outcome
    qual = []
    for dom in sorted(set(test["domain"])):
        ok = np.where((r_full == 1) & (test["domain"].values == dom))[0]
        for i in ok[rng.permutation(len(ok))[:1]]:
            row = pd.Series({"domain": dom, "rank": 1, "query": queries(test.iloc[[i]])[0], "title": pool_titles[gold[i]]})
            qual.append(case_block(len(qual) + 1, "Success case", row, [pool_titles[j] for j in topk(i)]))
    helped = np.where((r_text > 10) & (r_full <= 3))[0]
    helped = helped[np.argsort(-(r_text[helped] - r_full[helped]))][:3]
    for k, i in enumerate(helped, 1):
        row = pd.Series({"domain": test.iloc[i]["domain"], "rank": r_full[i], "query": queries(test.iloc[[i]])[0], "title": pool_titles[gold[i]]})
        qual.append(case_block(k, "Image-helped case", row, [pool_titles[j] for j in topk(i)]) +
                    rf"Text-only rank: {int(r_text[i])}; text+image rank: {int(r_full[i])}. \emph{{Why:}} \TODO{{what in the images explains this?}}" + "\n")
    write(tab / "qualitative.tex", "\n".join(qual) if qual else "% no examples")
    print(f"failures (rank>10): {len(fdf)} | images improved rank from >10 to <=3: {len(np.where((r_text > 10) & (r_full <= 3))[0])} | "
          f"images made rank worse: {(r_full > r_text).mean():.3f} | better: {(r_full < r_text).mean():.3f}")


def chroma_check(E, r_full: np.ndarray, tab: Path) -> None:
    from docmmir.serve import build_chroma

    path = ART / "chroma_eval"
    shutil.rmtree(path, ignore_errors=True)
    q, d, gold = E["q"], E["d"], E["gold"]
    col = build_chroma(path, d, [str(i) for i in range(len(d))], name="eval_index")
    ranks = []
    for s in range(0, len(q), 256):
        res = col.query(query_embeddings=q[s:s + 256].tolist(), n_results=100)
        for k, row in enumerate(res["ids"]):
            g = str(gold[s + k])
            ranks.append(row.index(g) + 1 if g in row else 101)
    ranks = np.array(ranks)
    body = ["Search & R@1 & R@5 & R@10 & MRR@10 & nDCG@10 \\\\", r"\hline"]
    for name, r in (("Exact (matrix product)", r_full), ("Chroma HNSW index", ranks)):
        m = metrics_from_ranks(r)
        body.append(f"{name} & {m['Recall@1']:.4f} & {m['Recall@5']:.4f} & {m['Recall@10']:.4f} & {m['MRR@10']:.4f} & {m['nDCG@10']:.4f} \\\\")
    write(tab / "table_index_parity.tex", wrap_table(body, "lccccc", "Exact search versus the approximate Chroma HNSW index (full model).", "tab:parity"))
    print(f"Chroma top-1 agreement with exact search: {(np.minimum(ranks, 2) == np.minimum(r_full, 2)).mean():.3f}")


# ----------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ART / "report_assets"))
    ap.add_argument("--cases-per-domain", type=int, default=2)
    ap.add_argument("--chroma-check", action="store_true")
    args = ap.parse_args()
    out = Path(args.out)
    tab, fig = out / "tables", out / "figures"

    if (ART / "results_A_overall.csv").exists():
        a = pd.read_csv(ART / "results_A_overall.csv")
        n = int(a["n_queries"].iloc[0])
        write(tab / "table_main_A.tex", metric_table(a, [BM25, FROZEN, TEXT], f"Experiment A (text only): official test split, "
              f"{n:,} queries ranked against all {n:,} test documents.".replace(",", "{,}"), "tab:mainA"))
        te = ART / "subset_main_test.parquet"
        if te.exists():
            write(tab / "dataset_stats_A.tex", dataset_stats(pd.read_parquet(te), "Statistics of the official test split used in experiment A "
                  "(words are whitespace-separated; chunks are the $\\le$180-word pieces fed to MiniLM).", "tab:statsA"))

    if (ART / "results_B_overall.csv").exists():
        b, bd = pd.read_csv(ART / "results_B_overall.csv"), pd.read_csv(ART / "results_B_by_domain.csv")
        z = np.load(ART / "ranks_B.npz")
        R = dict(zip(list(z["names"]), z["ranks"]))
        S = pd.read_parquet(ART / "sample_docs.parquet")
        n_q, n_pool = int(b["n_queries"].iloc[0]), len(S)
        cap = f"Experiment B (multimodal): {n_q} held-out queries ranked against all {n_pool} documents of the sample."
        write(tab / "table_main_B.tex", metric_table(b, [BM25, CLIP0, FROZEN, TEXT, FULL], "Retrieval performance. " + cap, "tab:mainB"))
        ablation = [FULL, TEXT, "Trained text+image, fixed alpha=0.0", "Trained text+image, fixed alpha=0.5", "Trained text+image, fixed alpha=0.7",
                    "Trained text+image, fixed alpha=0.8", "Trained text+image, fixed alpha=0.9", "Trained text+image, learned alpha (BCE)", FROZEN]
        write(tab / "table_ablation_B.tex", metric_table(b, ablation, "Ablation study. Full model = learned $\\alpha$, InfoNCE. "
              "Text-only = no visual information; fixed $\\alpha=0$ = no textual document information (image-only documents).", "tab:ablation"))
        write(tab / "table_domain_B.tex", domain_table(bd, [BM25, CLIP0, FROZEN, TEXT, FULL], "MRR@10", "MRR@10 per domain.", "tab:domain"))
        write(tab / "table_paired_B.tex", paired_table(R, "Paired bootstrap (1000 resamples) of the MRR difference between systems.", "tab:paired"))
        write(tab / "dataset_stats_B.tex", dataset_stats(S, "Statistics of the 35,399-document sample used in experiment B "
              "(words are whitespace-separated; chunks are the $\\le$180-word pieces fed to MiniLM).".replace("35,399", "35{,}399"), "tab:statsB"))
        figures(R, b, fig)
        emb = ART / "embeddings_B_fused.npz"
        if emb.exists():
            E = np.load(emb)
            error_analysis(S, E, R, tab, out, args.cases_per_domain)
            if args.chroma_check:
                chroma_check(E, R[FULL], tab)
    print("\nNow copy", out, "next to your report.tex and \\input the tables.")


if __name__ == "__main__":
    main()