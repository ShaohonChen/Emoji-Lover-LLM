#!/usr/bin/env python3
"""Download the Qwen4-Emoji-Lover-2048 dataset snapshot from Hugging Face.

Examples:
    python scripts/download_dataset.py
    python scripts/download_dataset.py --output-dir /path/to/dataset
"""

import argparse
from pathlib import Path

from huggingface_hub import snapshot_download


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPO_ID = "ShaohonChen/Qwen4-Emoji-Lover-2048"
DEFAULT_OUTPUT_DIR = ROOT / "data" / "Qwen4-Emoji-Lover-2048"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--revision", default="main")
    parser.add_argument("--force", action="store_true", help="Re-download files")
    args = parser.parse_args()

    path = snapshot_download(
        repo_id=args.repo_id,
        repo_type="dataset",
        revision=args.revision,
        local_dir=args.output_dir,
        force_download=args.force,
    )
    print(f"Downloaded {args.repo_id} to {path}")
    print("Configs: pairs, sft_emoji, sft_normal, dpo_style")


if __name__ == "__main__":
    main()
