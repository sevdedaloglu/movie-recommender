"""MovieLens loading, time-based split, and genre features."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "ml-latest-small"
ARTIFACT_DIR = ROOT / "artifacts"
TOWER_PATH = ARTIFACT_DIR / "two_tower.pt"
METRICS_PATH = ARTIFACT_DIR / "metrics.json"


def load_movielens(data_dir: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    folder = Path(data_dir) if data_dir is not None else DATA_DIR
    movies_path = folder / "movies.csv"
    ratings_path = folder / "ratings.csv"
    tags_path = folder / "tags.csv"
    missing = [str(p.name) for p in (movies_path, ratings_path, tags_path) if not p.exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing {', '.join(missing)} in {folder}. Run: py -3 scripts/download_data.py"
        )
    movies = pd.read_csv(movies_path)
    ratings = pd.read_csv(ratings_path)
    tags = pd.read_csv(tags_path)
    movies["movieId"] = movies["movieId"].astype(int)
    ratings["userId"] = ratings["userId"].astype(int)
    ratings["movieId"] = ratings["movieId"].astype(int)
    ratings["rating"] = ratings["rating"].astype(float)
    ratings["timestamp"] = ratings["timestamp"].astype(int)
    if len(tags):
        tags["userId"] = tags["userId"].astype(int)
        tags["movieId"] = tags["movieId"].astype(int)
    return movies, ratings, tags


def time_split(ratings: pd.DataFrame, test_frac: float = 0.2) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hold out each user's latest ratings. Users with fewer than 5 ratings stay in train."""
    train_parts: list[pd.DataFrame] = []
    test_parts: list[pd.DataFrame] = []
    for _, group in ratings.groupby("userId", sort=False):
        ordered = group.sort_values("timestamp")
        count = len(ordered)
        if count < 5:
            train_parts.append(ordered)
            continue
        n_test = max(1, int(round(count * test_frac)))
        n_test = min(n_test, count - 1)
        test_parts.append(ordered.iloc[-n_test:])
        train_parts.append(ordered.iloc[:-n_test])
    train = pd.concat(train_parts, ignore_index=True)
    test = pd.concat(test_parts, ignore_index=True) if test_parts else ratings.iloc[0:0].copy()
    return train, test


def split_genre_names(value: object) -> list[str]:
    if not isinstance(value, str) or value.strip() in {"", "(no genres listed)"}:
        return []
    return [part for part in value.split("|") if part]


def collect_genres(movies: pd.DataFrame) -> list[str]:
    found: set[str] = set()
    for value in movies["genres"]:
        found.update(split_genre_names(value))
    return sorted(found)


def item_genre_matrix(movies: pd.DataFrame, movie_ids: list[int], genre_names: list[str]) -> np.ndarray:
    index = {name: column for column, name in enumerate(genre_names)}
    by_movie = {int(mid): genres for mid, genres in zip(movies["movieId"], movies["genres"])}
    matrix = np.zeros((len(movie_ids), len(genre_names)), dtype=np.float32)
    for row, movie_id in enumerate(movie_ids):
        for name in split_genre_names(by_movie.get(int(movie_id), "")):
            column = index.get(name)
            if column is not None:
                matrix[row, column] = 1.0
    return matrix
