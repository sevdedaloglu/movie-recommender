"""Download the public MovieLens small dataset."""

from __future__ import annotations

import ssl
import sys
import zipfile
from pathlib import Path
from urllib.request import urlopen

import certifi

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from recsys.data import DATA_DIR

URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"


def main() -> None:
    movies = DATA_DIR / "movies.csv"
    if movies.exists():
        print(f"Already present: {DATA_DIR}")
        return
    DATA_DIR.parent.mkdir(parents=True, exist_ok=True)
    zip_path = DATA_DIR.parent / "ml-latest-small.zip"
    print(f"Downloading {URL}")
    context = ssl.create_default_context(cafile=certifi.where())
    with urlopen(URL, context=context) as response, zip_path.open("wb") as handle:
        handle.write(response.read())
    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(DATA_DIR.parent)
    print(f"Extracted to {DATA_DIR}")


if __name__ == "__main__":
    main()
