"""One entry point that fits every shelf and serves ranked movie lists."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from recsys.collaborative import ItemCollaborative, UserCollaborative
from recsys.content import ContentModel
from recsys.data import load_movielens
from recsys.heuristics import HeuristicShelves
from recsys.two_tower import TowerBundle, train_two_tower


@dataclass
class RecItem:
    movie_id: int
    title: str
    genres: str
    score: float
    why: str


@dataclass
class RecommendResult:
    strategy: str
    items: list[RecItem]
    fallback: str | None = None
    note: str | None = None


class UnknownMovie(KeyError):
    pass


class RecommendationEngine:
    def __init__(self) -> None:
        self.movies = pd.DataFrame()
        self.ratings = pd.DataFrame()
        self.movie_ids: list[int] = []
        self.mid_to_idx: dict[int, int] = {}
        self.titles: dict[int, str] = {}
        self.genre_of: dict[int, str] = {}
        self.seen: dict[int, set[int]] = {}
        self.likes: dict[int, list[tuple[int, float]]] = {}
        self.recent: dict[int, list[int]] = {}
        self.last_liked: dict[int, int] = {}
        self.content: ContentModel | None = None
        self.item_cf: ItemCollaborative | None = None
        self.user_cf: UserCollaborative | None = None
        self.heuristics: HeuristicShelves | None = None
        self.tower: TowerBundle | None = None

    def fit(
        self,
        movies: pd.DataFrame,
        ratings: pd.DataFrame,
        tags: pd.DataFrame,
        *,
        train_tower: bool = False,
        tower_epochs: int = 5,
        tower_emb: int = 32,
        tower_negatives: int = 4,
        tower_batch_size: int = 4096,
        seed: int = 42,
    ) -> "RecommendationEngine":
        self.movies = movies.reset_index(drop=True)
        self.ratings = ratings.reset_index(drop=True)
        self.movie_ids = [int(movie_id) for movie_id in self.movies["movieId"].tolist()]
        self.mid_to_idx = {movie_id: index for index, movie_id in enumerate(self.movie_ids)}
        self.titles = {int(movie_id): str(title) for movie_id, title in zip(self.movies["movieId"], self.movies["title"])}
        self.genre_of = {
            int(movie_id): str(genres) for movie_id, genres in zip(self.movies["movieId"], self.movies["genres"])
        }
        self.seen = {}
        self.likes = {}
        self.recent = {}
        self.last_liked = {}
        for user_id, group in self.ratings.groupby("userId"):
            ordered = group.sort_values("timestamp")
            user_id = int(user_id)
            self.seen[user_id] = {int(movie_id) for movie_id in ordered["movieId"].tolist()}
            self.recent[user_id] = list(reversed([int(movie_id) for movie_id in ordered["movieId"].tolist()]))
            liked = ordered[ordered["rating"] >= 4.0]
            self.likes[user_id] = [
                (int(movie_id), float(rating)) for movie_id, rating in zip(liked["movieId"], liked["rating"])
            ]
            if len(liked):
                self.last_liked[user_id] = int(liked.iloc[-1]["movieId"])
            elif len(ordered):
                self.last_liked[user_id] = int(ordered.iloc[-1]["movieId"])

        print("Fitting content model...")
        self.content = ContentModel.fit(self.movies, tags, self.movie_ids)
        print("Fitting item-item collaborative filter...")
        self.item_cf = ItemCollaborative.fit(self.ratings, self.movie_ids)
        print("Fitting user-user collaborative filter...")
        self.user_cf = UserCollaborative.fit(self.ratings, self.movie_ids)
        print("Fitting heuristic shelves...")
        self.heuristics = HeuristicShelves.fit(self.movies, self.ratings, self.movie_ids)
        if train_tower:
            print("Training two-tower model...")
            self.tower = train_two_tower(
                self.movies,
                self.ratings,
                self.movie_ids,
                epochs=tower_epochs,
                n_neg=tower_negatives,
                batch_size=tower_batch_size,
                emb=tower_emb,
                seed=seed,
            )
        return self

    @classmethod
    def from_csv_dir(cls, data_dir: Path) -> "RecommendationEngine":
        movies, ratings, tags = load_movielens(data_dir)
        return cls().fit(movies, ratings, tags, train_tower=False)

    def attach_tower(self, path: Path) -> None:
        self.tower = TowerBundle.load(path)
        print(f"Loaded two-tower checkpoint from {path}")

    def health(self) -> dict:
        return {
            "status": "ok",
            "movies": len(self.movie_ids),
            "ratings": int(len(self.ratings)),
            "users": len(self.seen),
            "two_tower": self.tower is not None,
        }

    def search(self, query: str, limit: int = 10) -> list[RecItem]:
        needle = query.strip().lower()
        found: list[RecItem] = []
        if not needle:
            return found
        for movie_id in self.movie_ids:
            title = self.titles.get(movie_id, "")
            if needle in title.lower():
                found.append(
                    RecItem(movie_id, title, self.genre_of.get(movie_id, ""), 1.0, "Title matches the query")
                )
            if len(found) >= limit:
                break
        return found

    def require_movie(self, movie_id: int) -> None:
        if int(movie_id) not in self.mid_to_idx:
            raise UnknownMovie(movie_id)

    def recommend_for_user(self, strategy: str, user_id: int, k: int = 10) -> RecommendResult:
        user_id = int(user_id)
        if user_id not in self.seen:
            popular = self._top(self.heuristics.popularity_scores(), k, set(), "Popular with a Bayesian prior")
            return RecommendResult(
                strategy=strategy,
                items=popular,
                fallback="popularity",
                note="This user has no rating history, so the popularity shelf is used.",
            )
        if strategy == "recent":
            return self._recent(user_id, k)
        scores, why = self._user_scores(strategy, user_id)
        items = self._top(scores, k, self.seen[user_id], why)
        if items:
            return RecommendResult(strategy=strategy, items=items)
        popular = self._top(self.heuristics.popularity_scores(), k, self.seen[user_id], "Popular with a Bayesian prior")
        return RecommendResult(
            strategy=strategy,
            items=popular,
            fallback="popularity",
            note="The requested model had no confident scores for this user.",
        )

    def recommend_for_movie(self, strategy: str, movie_id: int, k: int = 10) -> RecommendResult:
        self.require_movie(movie_id)
        movie_id = int(movie_id)
        if strategy == "content":
            scores = self.content.scores_for_item(movie_id)
            why = "Similar genres and tags"
        elif strategy == "item":
            scores = self.item_cf.scores_for_item(movie_id)
            why = "Rated by the same people in a similar way"
        elif strategy == "also_liked":
            scores = self.heuristics.also_liked_scores(movie_id)
            why = "Often liked by people who liked this title, down-weighted if it is already famous"
        elif strategy == "same_genre":
            scores = self.heuristics.same_genre_scores(movie_id)
            why = "Same primary genre, ranked by the Bayesian average"
        else:
            raise ValueError(strategy)
        items = self._top(scores, k, {movie_id}, why)
        return RecommendResult(strategy=strategy, items=items)

    def recommend_popular(self, k: int = 10) -> RecommendResult:
        items = self._top(self.heuristics.popularity_scores(), k, set(), "Popular with a Bayesian prior")
        return RecommendResult(strategy="popular", items=items)

    def recommend_onboarding(self, genres: list[str], k: int = 10) -> RecommendResult:
        """Cold start from an onboarding survey.

        Each chosen genre gets its own popular shelf, then the shelves are interleaved.
        Taking the union and sorting by global popularity would hide Animation behind
        Action blockbusters. A pure item-tower lookup drifts toward obscure titles near
        the genre centroid, so popularity stays the main signal and the tower only nudges.
        """
        why = "Popular titles in the chosen genres, with a small nudge from the item tower"
        note = None
        if self.tower is None:
            why = "Popular titles inside the genres chosen at onboarding"
            note = "Two-tower checkpoint is not loaded; popularity inside the selected genres is used."
        shelves = [self._top(self._onboarding_scores([genre]), k, set(), why) for genre in genres]
        items: list[RecItem] = []
        seen: set[int] = set()
        depth = 0
        while len(items) < k:
            added = False
            for shelf in shelves:
                if depth < len(shelf) and shelf[depth].movie_id not in seen:
                    items.append(shelf[depth])
                    seen.add(shelf[depth].movie_id)
                    added = True
                    if len(items) >= k:
                        break
            if not added:
                break
            depth += 1
        return RecommendResult(strategy="onboarding", items=items, note=note)

    def _onboarding_scores(self, genres: list[str]) -> np.ndarray:
        popular = self.heuristics.genre_filter_scores(genres, self.heuristics.popularity_scores())
        if self.tower is None:
            return popular
        tower_scores = self.heuristics.genre_filter_scores(
            genres,
            self._align_tower_scores(self.tower.scores_for_genres(genres), self.tower.movie_ids),
        )
        blended = 0.8 * _minmax(popular) + 0.2 * _minmax(tower_scores)
        return np.where(np.isfinite(popular), blended, -np.inf)

    def _recent(self, user_id: int, k: int) -> RecommendResult:
        history = []
        for movie_id in self.recent.get(user_id, []):
            if movie_id in {item.movie_id for item in history}:
                continue
            history.append(
                RecItem(
                    movie_id,
                    self.titles.get(movie_id, str(movie_id)),
                    self.genre_of.get(movie_id, ""),
                    float(len(self.recent[user_id]) - len(history)),
                    "Recently rated by this user",
                )
            )
            if len(history) >= k:
                break
        return RecommendResult(strategy="recent", items=history)

    def _user_scores(self, strategy: str, user_id: int) -> tuple[np.ndarray, str]:
        if strategy == "content":
            return self.content.scores_for_likes(self.likes.get(user_id) or self._all_weights(user_id)), "Matches the genres and tags you rated highly"
        if strategy == "item":
            return self.item_cf.scores_for_user(user_id), "Close to titles you rated, via item similarity"
        if strategy == "user":
            return self.user_cf.scores_for_user(user_id), "Liked by people with similar taste"
        if strategy == "popular":
            return self.heuristics.popularity_scores(), "Popular with a Bayesian prior"
        if strategy == "also_liked":
            return self.heuristics.also_liked_for_user(user_id), "Co-liked with titles you already like"
        if strategy == "because_recent":
            anchor = self.last_liked.get(user_id)
            if anchor is None:
                return np.full(len(self.movie_ids), -np.inf), "Similar to your latest liked title"
            return self.content.scores_for_item(anchor), f"Because you liked {self.titles.get(anchor, anchor)}"
        if strategy == "two_tower":
            if self.tower is None:
                return np.full(len(self.movie_ids), -np.inf), "Two-tower retrieval"
            raw = self.tower.scores_for_user(user_id)
            if raw is None:
                return np.full(len(self.movie_ids), -np.inf), "Two-tower retrieval"
            return self._align_tower_scores(raw, self.tower.movie_ids), "Retrieved by the two-tower dot product"
        if strategy == "hybrid":
            return self._hybrid_scores(user_id)
        raise ValueError(strategy)

    def _all_weights(self, user_id: int) -> list[tuple[int, float]]:
        group = self.ratings[self.ratings["userId"] == user_id]
        return [(int(movie_id), float(rating)) for movie_id, rating in zip(group["movieId"], group["rating"])]

    def _align_tower_scores(self, raw: np.ndarray, tower_movie_ids: list[int]) -> np.ndarray:
        scores = np.full(len(self.movie_ids), -np.inf, dtype=np.float64)
        for movie_id, value in zip(tower_movie_ids, raw):
            index = self.mid_to_idx.get(int(movie_id))
            if index is not None and np.isfinite(value):
                scores[index] = float(value)
        return scores

    def _hybrid_scores(self, user_id: int) -> tuple[np.ndarray, str]:
        parts: list[tuple[np.ndarray, float]] = []
        if self.tower is not None and self.tower.scores_for_user(user_id) is not None:
            raw = self.tower.scores_for_user(user_id)
            parts.append((self._align_tower_scores(raw, self.tower.movie_ids), 0.5))
            parts.append((self.item_cf.scores_for_user(user_id), 0.3))
            parts.append((self.content.scores_for_likes(self.likes.get(user_id) or self._all_weights(user_id)), 0.2))
            why = "Hybrid of two-tower, item similarity, and content, then diversified"
        else:
            parts.append((self.item_cf.scores_for_user(user_id), 0.6))
            parts.append((self.content.scores_for_likes(self.likes.get(user_id) or self._all_weights(user_id)), 0.4))
            why = "Hybrid of item similarity and content, then diversified"
        blended = np.zeros(len(self.movie_ids), dtype=np.float64)
        candidate = np.zeros(len(self.movie_ids), dtype=bool)
        for scores, weight in parts:
            finite = np.isfinite(scores)
            if not finite.any():
                continue
            top_index = np.argsort(-np.where(finite, scores, -np.inf))[:300]
            top_index = [int(index) for index in top_index if finite[int(index)]]
            if not top_index:
                continue
            chosen = scores[top_index]
            low = float(chosen.min())
            high = float(chosen.max())
            span = high - low
            for index, value in zip(top_index, chosen):
                normalized = 0.5 if span < 1e-9 else (float(value) - low) / span
                blended[index] += weight * normalized
                candidate[index] = True
        blended = np.where(candidate, blended, -np.inf)
        diversified = self._mmr(blended, k_pool=80, lam=0.85)
        return diversified, why

    def _mmr(self, scores: np.ndarray, k_pool: int, lam: float) -> np.ndarray:
        finite = np.flatnonzero(np.isfinite(scores))
        if len(finite) == 0:
            return scores
        order = finite[np.argsort(-scores[finite])][:k_pool]
        selected: list[int] = []
        remaining = [int(index) for index in order]
        reranked = np.full(len(scores), -np.inf, dtype=np.float64)
        position = 0
        while remaining:
            best_index = None
            best_value = -1e18
            for index in remaining:
                if not selected:
                    redundancy = 0.0
                else:
                    redundancy = max(
                        _jaccard(self.heuristics.genre_sets.get(self.movie_ids[index], set()),
                                 self.heuristics.genre_sets.get(self.movie_ids[chosen], set()))
                        for chosen in selected
                    )
                value = lam * float(scores[index]) - (1.0 - lam) * redundancy
                if value > best_value:
                    best_value = value
                    best_index = index
            selected.append(best_index)
            remaining.remove(best_index)
            reranked[best_index] = float(k_pool - position)
            position += 1
        return reranked

    def _top(self, scores: np.ndarray, k: int, ban: set[int], why: str) -> list[RecItem]:
        ranked = np.array(scores, dtype=np.float64, copy=True)
        for movie_id in ban:
            index = self.mid_to_idx.get(int(movie_id))
            if index is not None:
                ranked[index] = -np.inf
        items: list[RecItem] = []
        for index in np.argsort(-ranked):
            if not np.isfinite(ranked[index]):
                break
            movie_id = int(self.movie_ids[int(index)])
            items.append(
                RecItem(
                    movie_id=movie_id,
                    title=self.titles.get(movie_id, str(movie_id)),
                    genres=self.genre_of.get(movie_id, ""),
                    score=float(ranked[index]),
                    why=why,
                )
            )
            if len(items) >= k:
                break
        return items


def _minmax(scores: np.ndarray) -> np.ndarray:
    scaled = np.zeros(len(scores), dtype=np.float64)
    finite = np.isfinite(scores)
    if not finite.any():
        return scaled
    low = float(scores[finite].min())
    high = float(scores[finite].max())
    span = high - low
    if span < 1e-9:
        scaled[finite] = 0.5
    else:
        scaled[finite] = (scores[finite] - low) / span
    return scaled


def _jaccard(left: set[str], right: set[str]) -> float:
    union = left | right
    if not union:
        return 0.0
    return len(left & right) / len(union)
