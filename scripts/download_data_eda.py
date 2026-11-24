"""Download the project datasets into data/raw/ and record sizes and checksums.

Usage (from the project folder, with the virtual environment active):
    python scripts/download_data.py --armnetbench-repo <owner/name>
    python scripts/download_data.py --skip-robomimic --armnetbench-repo <owner/name>
"""
import argparse
import hashlib
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

ROBOMIMIC_REPO = "amandlek/robomimic"
ROBOMIMIC_FILE = "v1.5/can/mg/low_dim_sparse_v15.hdf5"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--armnetbench-repo", help="Hugging Face dataset id, e.g. owner/ArmNetBench")
    p.add_argument("--skip-robomimic", action="store_true")
    p.add_argument("--skip-armnetbench", action="store_true")
    args = p.parse_args()

    downloaded = []

    if not args.skip_robomimic:
        print(f"Downloading {ROBOMIMIC_FILE} (about 1.1 GB) ...")
        path = hf_hub_download(
            repo_id=ROBOMIMIC_REPO,
            filename=ROBOMIMIC_FILE,
            repo_type="dataset",
            local_dir=RAW / "robomimic",
        )
        downloaded.append(Path(path))

    if not args.skip_armnetbench:
        if not args.armnetbench_repo:
            raise SystemExit(
                "Give --armnetbench-repo <owner/name> (from the ArmNetBench link in the team plan), "
                "or use --skip-armnetbench."
            )
        print(f"Downloading data/ and meta/ from {args.armnetbench_repo} (about 54 MB) ...")
        folder = snapshot_download(
            repo_id=args.armnetbench_repo,
            repo_type="dataset",
            allow_patterns=["data/*", "data/**", "meta/*", "meta/**"],
            local_dir=RAW / "armnetbench",
        )
        downloaded.extend(
            f for f in Path(folder).rglob("*")
            if f.is_file() and ".cache" not in f.parts
        )

    lines = []
    for f in sorted(downloaded):
        rel = f.relative_to(RAW)
        size_mb = f.stat().st_size / 1e6
        lines.append(f"{rel.as_posix()}\t{size_mb:.1f} MB\t{sha256(f)}")
    out = RAW / "checksums.txt"
    with open(out, "a", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"Done: {len(downloaded)} files. Sizes and checksums appended to {out}")

    rm = RAW / "robomimic" / ROBOMIMIC_FILE
    if rm.exists() and rm.stat().st_size < 0.9e9:
        print("WARNING: the RoboMimic file is smaller than expected (about 1.1 GB). Re-run the download.")


if __name__ == "__main__":
    main()
