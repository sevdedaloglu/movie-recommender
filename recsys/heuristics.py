"""Rule-based shelves used when a learned model is a poor fit."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd

from recsys.data import split_genre_names


class HeuristicShelves:
    def __init__(
        self,
        movie_ids: list[int],
        weighted_rating: dict[int, float],
        rating_count: dict[int, int],
        primary_genre: dict[int, str],
        genre_sets: dict[int, set[str]],
        liked_by_user: dict[int, list[int]],
        users_who_liked: dict[int, list[int]],
        prior_strength: float,
        global_mean: float,
    ) -> None:
        self.movie_ids = [int(movie_id) for movie_id in movie_ids]
        self.mid_to_idx = {movie_id: index for index, movie_id in enumerate(self.movie_ids)}
        self.weighted_rating = weighted_rating
        self.rating_count = rating_count
        self.primary_genre = primary_genre
        self.genre_sets = genre_sets
        self.liked_by_user = liked_by_user
        self.users_who_liked = users_who_liked
        self.prior_strength = prior_strength
        self.global_mean = global_mean
        self._also_cache: dict[int, dict[int, float]] = {}

    @classmethod
    def fit(cls, movies: pd.DataFrame, ratings: pd.DataFrame, movie_ids: list[int], prior_strength: float = 20.0) -> "HeuristicShelves":
        global_mean = float(ratings["rating"].mean()) if len(ratings) else 3.0
        grouped = ratings.groupby("movieId")["rating"].agg(["mean", "count"])
        weighted: dict[int, float] = {}
        counts: dict[int, int] = {}
        for movie_id, row in grouped.iterrows():
            votes = float(row["count"])
            average = float(row["mean"])
            weighted[int(movie_id)] = (votes / (votes + prior_strength)) * average + (
                prior_strength / (votes + prior_strength)
            ) * global_mean
            counts[int(movie_id)] = int(votes)

        primary: dict[int, str] = {}
        genres: dict[int, set[str]] = {}
        for movie_id, value in zip(movies["movieId"], movies["genres"]):
            names = split_genre_names(value)
            primary[int(movie_id)] = names[0] if names else "Unknown"
            genres[int(movie_id)] = set(names)

        liked_by_user: dict[int, list[int]] = {}
        users_who_liked: dict[int, list[int]] = defaultdict(list)
        liked = ratings[ratings["rating"] >= 4.0]
        for user_id, group in liked.groupby("userId"):
            movie_list = [int(movie_id) for movie_id in group["movieId"].tolist()]
            liked_by_user[int(user_id)] = movie_list
            for movie_id in movie_list:
                users_who_liked[movie_id].append(int(user_id))

        return cls(
            movie_ids,
            weighted,
            counts,
            primary,
            genres,
            liked_by_user,
            users_who_liked,
            prior_strength,
            global_mean,
        )

    def popularity_scores(self) -> np.ndarray:
        return np.array(
            [self.weighted_rating.get(movie_id, -np.inf) for movie_id in self.movie_ids],
            dtype=np.float64,
        )

    def same_genre_scores(self, movie_id: int) -> np.ndarray:
        genre = self.primary_genre.get(int(movie_id), "Unknown")
        scores = np.full(len(self.movie_ids), -np.inf, dtype=np.float64)
        for index, candidate in enumerate(self.movie_ids):
            if self.primary_genre.get(candidate) == genre:
                scores[index] = self.weighted_rating.get(candidate, -np.inf)
        return scores

    def genre_filter_scores(self, genres: list[str], base_scores: np.ndarray) -> np.ndarray:
        requested = {genre.strip() for genre in genres if genre and genre.strip()}
        scores = np.full(len(self.movie_ids), -np.inf, dtype=np.float64)
        for index, movie_id in enumerate(self.movie_ids):
            if self.genre_sets.get(movie_id, set()) & requested:
                scores[index] = base_scores[index]
        if not np.isfinite(scores).any():
            return base_scores.copy()
        return scores

    def _also_map(self, movie_id: int) -> dict[int, float]:
        movie_id = int(movie_id)
        cached = self._also_cache.get(movie_id)
        if cached is not None:
            return cached
        counts: dict[int, int] = defaultdict(int)
        for user_id in self.users_who_liked.get(movie_id, []):
            for other in self.liked_by_user.get(user_id, []):
                if other != movie_id:
                    counts[other] += 1
        keep_rare = len(counts) <= 10
        mapped: dict[int, float] = {}
        for other, times in counts.items():
            if other not in self.mid_to_idx:
                continue
            if times < 2 and not keep_rare:
                continue
            mapped[other] = times / float(np.log1p(self.rating_count.get(other, 1)))
        self._also_cache[movie_id] = mapped
        return mapped

    def also_liked_scores(self, movie_id: int) -> np.ndarray:
        scores = np.full(len(self.movie_ids), -np.inf, dtype=np.float64)
        for other, value in self._also_map(movie_id).items():
            scores[self.mid_to_idx[other]] = value
        return scores

    def also_liked_for_user(self, user_id: int) -> np.ndarray:
        combined: dict[int, float] = defaultdict(float)
        for movie_id in self.liked_by_user.get(int(user_id), []):
            for other, value in self._also_map(movie_id).items():
                combined[other] += value
        scores = np.full(len(self.movie_ids), -np.inf, dtype=np.float64)
        for movie_id, value in combined.items():
            index = self.mid_to_idx.get(movie_id)
            if index is not None:
                scores[index] = value
        return scores

    def popularity_fraction(self, n_users: int) -> dict[int, float]:
        denominator = max(n_users, 1)
        return {
            movie_id: self.rating_count.get(movie_id, 0) / denominator for movie_id in self.movie_ids
        }
