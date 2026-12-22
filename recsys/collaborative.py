"""User-user and item-item collaborative filtering on mean-centered ratings."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.neighbors import NearestNeighbors


def _centered_histories(
    ratings: pd.DataFrame, movie_ids: list[int]
) -> tuple[dict[int, float], dict[int, list[tuple[int, float]]]]:
    known = set(int(movie_id) for movie_id in movie_ids)
    means: dict[int, float] = {}
    histories: dict[int, list[tuple[int, float]]] = {}
    for user_id, group in ratings.groupby("userId"):
        mean = float(group["rating"].mean())
        history: list[tuple[int, float]] = []
        for movie_id, rating in zip(group["movieId"], group["rating"]):
            movie_id = int(movie_id)
            if movie_id not in known:
                continue
            history.append((movie_id, float(rating) - mean))
        means[int(user_id)] = mean
        histories[int(user_id)] = history
    return means, histories


class ItemCollaborative:
    def __init__(
        self,
        movie_ids: list[int],
        user_means: dict[int, float],
        histories: dict[int, list[tuple[int, float]]],
        neighbor_index: np.ndarray,
        neighbor_similarity: np.ndarray,
    ) -> None:
        self.movie_ids = [int(movie_id) for movie_id in movie_ids]
        self.mid_to_idx = {movie_id: index for index, movie_id in enumerate(self.movie_ids)}
        self.user_means = user_means
        self.histories = histories
        self.neighbor_index = neighbor_index
        self.neighbor_similarity = neighbor_similarity

    @classmethod
    def fit(cls, ratings: pd.DataFrame, movie_ids: list[int], neighbors: int = 50) -> "ItemCollaborative":
        means, histories = _centered_histories(ratings, movie_ids)
        user_ids = sorted(histories)
        uid_to_idx = {user_id: index for index, user_id in enumerate(user_ids)}
        mid_to_idx = {int(movie_id): index for index, movie_id in enumerate(movie_ids)}
        rows: list[int] = []
        cols: list[int] = []
        values: list[float] = []
        for user_id, history in histories.items():
            user_index = uid_to_idx[user_id]
            for movie_id, centered in history:
                rows.append(mid_to_idx[movie_id])
                cols.append(user_index)
                values.append(centered)
        item_user = csr_matrix(
            (values, (rows, cols)),
            shape=(len(movie_ids), max(len(user_ids), 1)),
        )
        n_neighbors = max(1, min(neighbors, len(movie_ids)))
        model = NearestNeighbors(n_neighbors=n_neighbors, metric="cosine", algorithm="brute")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(item_user)
            distances, indices = model.kneighbors(item_user, n_neighbors=n_neighbors)
        similarity = np.nan_to_num(1.0 - distances, nan=0.0, posinf=0.0, neginf=0.0)
        similarity[similarity < 0] = 0.0
        return cls(movie_ids, means, histories, indices, similarity.astype(np.float64))

    def scores_for_user(self, user_id: int) -> np.ndarray:
        """Rank by the summed push from items the user rated above their own mean.

        Dividing by support is the right rating estimate, but it promotes a niche
        title that matched one extreme rating. Top-N uses the unnormalized sum.
        """
        scores = np.zeros(len(self.movie_ids), dtype=np.float64)
        for movie_id, centered in self.histories.get(int(user_id), []):
            if centered <= 0:
                continue
            item_index = self.mid_to_idx[movie_id]
            neighbors = self.neighbor_index[item_index]
            weights = self.neighbor_similarity[item_index]
            scores[neighbors] += weights * centered
        scores[scores <= 0] = -np.inf
        return scores

    def scores_for_item(self, movie_id: int) -> np.ndarray:
        item_index = self.mid_to_idx[int(movie_id)]
        scores = np.full(len(self.movie_ids), -np.inf, dtype=np.float64)
        neighbors = self.neighbor_index[item_index]
        scores[neighbors] = self.neighbor_similarity[item_index]
        return scores

    def predict_rating(self, user_id: int, movie_id: int) -> float | None:
        if int(user_id) not in self.user_means or int(movie_id) not in self.mid_to_idx:
            return None
        item_index = self.mid_to_idx[int(movie_id)]
        neighbor_weight = {
            int(index): float(weight)
            for index, weight in zip(self.neighbor_index[item_index], self.neighbor_similarity[item_index])
        }
        numerator = 0.0
        denominator = 0.0
        for seen_id, centered in self.histories.get(int(user_id), []):
            weight = neighbor_weight.get(self.mid_to_idx[seen_id], 0.0)
            if weight <= 0:
                continue
            numerator += weight * centered
            denominator += weight
        if denominator <= 0:
            return None
        return self.user_means[int(user_id)] + numerator / denominator


class UserCollaborative:
    def __init__(
        self,
        movie_ids: list[int],
        user_ids: list[int],
        user_means: dict[int, float],
        centered_by_user: dict[int, dict[int, float]],
        neighbor_index: np.ndarray,
        neighbor_similarity: np.ndarray,
    ) -> None:
        self.movie_ids = [int(movie_id) for movie_id in movie_ids]
        self.mid_to_idx = {movie_id: index for index, movie_id in enumerate(self.movie_ids)}
        self.user_ids = [int(user_id) for user_id in user_ids]
        self.uid_to_idx = {user_id: index for index, user_id in enumerate(self.user_ids)}
        self.user_means = user_means
        self.centered_by_user = centered_by_user
        self.neighbor_index = neighbor_index
        self.neighbor_similarity = neighbor_similarity

    @classmethod
    def fit(cls, ratings: pd.DataFrame, movie_ids: list[int], neighbors: int = 40) -> "UserCollaborative":
        means, histories = _centered_histories(ratings, movie_ids)
        user_ids = sorted(histories)
        uid_to_idx = {user_id: index for index, user_id in enumerate(user_ids)}
        mid_to_idx = {int(movie_id): index for index, movie_id in enumerate(movie_ids)}
        centered = {
            user_id: {movie_id: value for movie_id, value in history}
            for user_id, history in histories.items()
        }
        rows: list[int] = []
        cols: list[int] = []
        values: list[float] = []
        for user_id, history in histories.items():
            user_index = uid_to_idx[user_id]
            for movie_id, value in history:
                rows.append(user_index)
                cols.append(mid_to_idx[movie_id])
                values.append(value)
        user_item = csr_matrix(
            (values, (rows, cols)),
            shape=(max(len(user_ids), 1), max(len(movie_ids), 1)),
        )
        n_neighbors = max(1, min(neighbors, max(len(user_ids), 1)))
        model = NearestNeighbors(n_neighbors=n_neighbors, metric="cosine", algorithm="brute")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(user_item)
            distances, indices = model.kneighbors(user_item, n_neighbors=n_neighbors)
        similarity = np.nan_to_num(1.0 - distances, nan=0.0, posinf=0.0, neginf=0.0)
        similarity[similarity < 0] = 0.0
        return cls(movie_ids, user_ids, means, centered, indices, similarity.astype(np.float64))

    def scores_for_user(self, user_id: int) -> np.ndarray:
        """Rank by summed positive signals from similar users, not by the averaged residual."""
        scores = np.zeros(len(self.movie_ids), dtype=np.float64)
        user_index = self.uid_to_idx.get(int(user_id))
        if user_index is None:
            return np.full(len(self.movie_ids), -np.inf, dtype=np.float64)
        for neighbor_index, weight in zip(self.neighbor_index[user_index], self.neighbor_similarity[user_index]):
            weight = float(weight)
            if weight <= 0:
                continue
            neighbor_id = self.user_ids[int(neighbor_index)]
            if neighbor_id == int(user_id):
                continue
            for movie_id, centered in self.centered_by_user.get(neighbor_id, {}).items():
                if centered <= 0:
                    continue
                scores[self.mid_to_idx[movie_id]] += weight * centered
        scores[scores <= 0] = -np.inf
        return scores

    def predict_rating(self, user_id: int, movie_id: int) -> float | None:
        user_index = self.uid_to_idx.get(int(user_id))
        if user_index is None or int(movie_id) not in self.mid_to_idx:
            return None
        numerator = 0.0
        denominator = 0.0
        for neighbor_index, weight in zip(self.neighbor_index[user_index], self.neighbor_similarity[user_index]):
            weight = float(weight)
            neighbor_id = self.user_ids[int(neighbor_index)]
            if weight <= 0 or neighbor_id == int(user_id):
                continue
            centered = self.centered_by_user.get(neighbor_id, {}).get(int(movie_id))
            if centered is None:
                continue
            numerator += weight * centered
            denominator += weight
        if denominator <= 0:
            return None
        return self.user_means[int(user_id)] + numerator / denominator
