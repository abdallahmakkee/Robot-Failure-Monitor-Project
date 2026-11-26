"""Download the project data into data/raw and check every file's size.

Usage:
    python scripts/download_data.py            # simulator + real-arm joint data (~1.5 GB)
    python scripts/download_data.py --videos   # also the 25 ring-task demo videos (2.9 GB)

Run it again at any time: finished files are skipped, broken ones resume.
Uses only built-in Python, so it works before installing requirements.
"""
import argparse
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
ROBOMIMIC = "robomimic/robomimic_datasets"              # simulator data (moved from amandlek/robomimic)
ARMNET = "armnet/armnetbench_v01_lerobot_so101"         # real SO-101 arm data
SIM_FILES = ["v1.5/can/mg/low_dim_sparse_v15.hdf5",     # main simulated task
             "v1.5/lift/mg/low_dim_sparse_v15.hdf5",    # sanity-check task
             "v1.5/can/ph/low_dim_v15.hdf5"]            # human demos, to train our own robot policy


def list_files(repo):
    """Ask Hugging Face for every file in a dataset and its size in bytes."""
    url = f"https://huggingface.co/api/datasets/{repo}?blobs=true"
    with urllib.request.urlopen(url) as r:
        return {f["rfilename"]: f.get("size") for f in json.load(r)["siblings"]}


def fetch(repo, name, size, dest):
    """Download one file to dest, resuming a partial .part file if present."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size == size:
        print("ok      ", name)
        return
    part = dest.with_name(dest.name + ".part")
    have = part.stat().st_size if part.exists() else 0
    if have > size:                       # corrupted partial file: start again
        part.unlink()
        have = 0
    headers = {"Range": f"bytes={have}-"} if have else {}
    url = f"https://huggingface.co/datasets/{repo}/resolve/main/{name}"
    print(f"download {name} ({size / 1e6:.0f} MB)")
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers)) as r:
        mode = "ab" if have and r.status == 206 else "wb"   # 206 = resume accepted
        with open(part, mode) as out:
            while chunk := r.read(1 << 20):
                out.write(chunk)
    if part.stat().st_size != size:
        sys.exit(f"Size mismatch for {name}. Run the script again to resume.")
    part.replace(dest)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--videos", action="store_true",
                        help="also download the 25 demo video files")
    args = parser.parse_args()

    sim = list_files(ROBOMIMIC)
    for name in SIM_FILES:
        fetch(ROBOMIMIC, name, sim[name], RAW / "robomimic" / name)

    arm = list_files(ARMNET)
    wanted = sorted(n for n in arm if n.startswith(("data/", "meta/")))
    if args.videos:
        wanted += (ROOT / "configs" / "demo_videos.txt").read_text().split()
    for name in wanted:
        fetch(ARMNET, name, arm[name], RAW / "armnetbench" / name)
    print("All files present with the expected sizes.")


if __name__ == "__main__":
    main()
