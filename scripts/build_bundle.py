"""ONE command that builds the inference bundle used by the Docker image.

  python scripts/build_bundle.py --mode full   # sample download -> text embeddings -> stream images -> train -> bundle
  python scripts/build_bundle.py --mode text   # fallback: frozen-MiniLM text-only bundle (no images, no training; minutes on a GPU)

Every step is resumable: just run the same command again after an interruption.
--parts N (full mode): read only the first N of the 19 image-archive parts. Documents whose images are not
read fall back to their text vector, so a shorter run still gives a valid (partly image-aware) model.
"""
import argparse
import subprocess
import sys
from pathlib import Path

from docmmir.core import ART, DATA, ensure_dirs

HERE = Path(__file__).parent


def run(cmd: list[str], dry: bool) -> None:
    print("\n$ python", " ".join(cmd), flush=True)
    if not dry:
        subprocess.run([sys.executable, str(HERE / cmd[0]), *cmd[1:]], check=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["full", "text"], default="full")
    ap.add_argument("--parts", type=int, default=19, help="full mode: number of image-archive parts to read (max 19)")
    ap.add_argument("--out", default="bundle")
    ap.add_argument("--dry-run", action="store_true", help="only print the commands")
    args = ap.parse_args()
    ensure_dirs()

    if not list((DATA / "sample").glob("*.parquet")):
        run(["01_download.py", "--skip-main"], args.dry_run)
    run(["02_embed_text.py", "--source", "sample"], args.dry_run)

    if args.mode == "text":
        run(["export_text_bundle.py", "--out", args.out], args.dry_run)
    else:
        flag = ART / f"images_done_{args.parts}.flag"
        if not flag.exists():
            run(["03_embed_images.py", "--parts", str(args.parts)], args.dry_run)
            if not args.dry_run:
                flag.write_text("done\n")
        if not (ART / "model_B_fused.pt").exists():
            run(["04_run_experiment.py", "--experiment", "B", "--quick"], args.dry_run)
        run(["05_export_bundle.py", "--out", args.out], args.dry_run)
    print(f"\nbundle ready in ./{args.out}  ->  commit it and push (see README, 'Docker').")


if __name__ == "__main__":
    main()