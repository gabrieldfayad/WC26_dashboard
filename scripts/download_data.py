"""Download the Kaggle datasets used by this project into ``data/raw/``.

Requires Kaggle API credentials, either via a ``~/.kaggle/kaggle.json`` file
or via the ``KAGGLE_USERNAME`` / ``KAGGLE_KEY`` environment variables (see
``.env.example``).

Usage:
    python scripts/download_data.py
"""

from __future__ import annotations

import os
import sys
import zipfile
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT_DIR / "data" / "raw"

DATASETS: dict[str, str] = {
    "fifa_world_cup_2026": "mominullptr/fifa-world-cup-2026-dataset",
    "fifa_world_cup_history": "harrachimustapha/fifa-world-cup-team-dataset",
}


def _ensure_credentials() -> None:
    """Load credentials from ``.env`` and expose them the way kaggle expects.

    Raises:
        SystemExit: If no Kaggle credentials can be found anywhere.
    """
    load_dotenv(ROOT_DIR / ".env")

    if (Path.home() / ".kaggle" / "kaggle.json").exists():
        return

    username = os.environ.get("KAGGLE_USERNAME")
    key = os.environ.get("KAGGLE_KEY")
    if not username or not key:
        sys.exit(
            "Kaggle credentials not found. Create a .env file from .env.example "
            "(KAGGLE_USERNAME / KAGGLE_KEY) or place a kaggle.json in ~/.kaggle/."
        )
    # kaggle's client reads these env vars directly at import time.
    os.environ["KAGGLE_USERNAME"] = username
    os.environ["KAGGLE_KEY"] = key


def download_dataset(slug: str, dest_subdir: str) -> None:
    """Download and extract a single Kaggle dataset.

    Args:
        slug: Kaggle dataset identifier, e.g. ``"owner/dataset-name"``.
        dest_subdir: Folder name under ``data/raw/`` to extract into.
    """
    from kaggle.api.kaggle_api_extended import KaggleApi

    dest = RAW_DIR / dest_subdir
    dest.mkdir(parents=True, exist_ok=True)

    api = KaggleApi()
    api.authenticate()

    print(f"Downloading {slug} -> {dest}")
    api.dataset_download_files(slug, path=str(dest), unzip=False, quiet=False)

    for zip_path in dest.glob("*.zip"):
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(dest)
        zip_path.unlink()

    print(f"Done: {dest}")


def main() -> None:
    """Download every dataset listed in ``DATASETS``."""
    _ensure_credentials()
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    for dest_subdir, slug in DATASETS.items():
        try:
            download_dataset(slug, dest_subdir)
        except Exception as exc:  # noqa: BLE001 - surface any API/network failure clearly
            print(f"Failed to download {slug}: {exc}", file=sys.stderr)
            sys.exit(1)


if __name__ == "__main__":
    main()
