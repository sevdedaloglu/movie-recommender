"""Content-based recommendations from genres and user tags."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer


class ContentModel:
    def __init__(self, movie_ids: list[int], matrix) -> None:
        self.movie_ids = [int(movie_id) for movie_id in movie_ids]
        self.mid_to_idx = {movie_id: index for index, movie_id in enumerate(self.movie_ids)}
        self.X = matrix

    @classmethod
    def fit(cls, movies: pd.DataFrame, tags: pd.DataFrame, movie_ids: list[int]) -> "ContentModel":
        genre_map = {int(mid): genres for mid, genres in zip(movies["movieId"], movies["genres"])}
        tag_map: dict[int, str] = {}
        if tags is not None and len(tags):
            grouped = tags.groupby("movieId")["tag"].apply(
                lambda series: " ".join(str(tag).lower() for tag in series)
            )
            tag_map = {int(movie_id): text for movie_id, text in grouped.items()}

        documents: list[str] = []
        for movie_id in movie_ids:
            genres = genre_map.get(int(movie_id), "")
            if not isinstance(genres, str) or genres.strip() == "(no genres listed)":
                genres = ""
            text = f"{genres.replace('|', ' ')} {tag_map.get(int(movie_id), '')}".strip()
            documents.append(text or "unknown")

        vectorizer = TfidfVectorizer(min_df=1, stop_words="english")
        matrix = vectorizer.fit_transform(documents)
        return cls(movie_ids, matrix)

    def scores_for_item(self, movie_id: int) -> np.ndarray:
        row = self.mid_to_idx[int(movie_id)]
        return _as_vector(self.X @ self.X[row].T)

    def scores_for_likes(self, likes: list[tuple[int, float]]) -> np.ndarray:
        width = self.X.shape[1]
        accumulated = np.zeros(width, dtype=np.float64)
        weight_sum = 0.0
        for movie_id, weight in likes:
            row = self.mid_to_idx.get(int(movie_id))
            if row is None or weight <= 0:
                continue
            accumulated += np.asarray(self.X[row].todense()).ravel() * float(weight)
            weight_sum += float(weight)
        scores = np.full(len(self.movie_ids), -np.inf, dtype=np.float64)
        if weight_sum <= 0:
            return scores
        profile = accumulated / weight_sum
        norm = np.linalg.norm(profile)
        if norm < 1e-12:
            return scores
        profile /= norm
        scores[:] = _as_vector(self.X @ profile)
        return scores


def _as_vector(value) -> np.ndarray:
    if hasattr(value, "toarray"):
        value = value.toarray()
    return np.asarray(value, dtype=np.float64).ravel()
