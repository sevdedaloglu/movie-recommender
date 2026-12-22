"""Two-tower retrieval model: a user tower and an item tower scored by dot product.

This is the same retrieval pattern used by large video and commerce platforms:
each side is encoded separately, then nearest items are the closest item vectors.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

from recsys.data import collect_genres, item_genre_matrix


class TwoTower(nn.Module):
    def __init__(self, n_users: int, n_items: int, n_genres: int, emb: int = 32, hidden: int = 64, out: int = 32) -> None:
        super().__init__()
        self.user_emb = nn.Embedding(n_users, emb)
        self.item_emb = nn.Embedding(n_items, emb)
        self.user_mlp = nn.Sequential(
            nn.Linear(emb + n_genres, hidden),
            nn.ReLU(),
            nn.Linear(hidden, out),
        )
        self.item_mlp = nn.Sequential(
            nn.Linear(emb + n_genres, hidden),
            nn.ReLU(),
            nn.Linear(hidden, out),
        )
        nn.init.normal_(self.user_emb.weight, std=0.01)
        nn.init.normal_(self.item_emb.weight, std=0.01)

    def user_vector(self, users: torch.Tensor, user_genres: torch.Tensor) -> torch.Tensor:
        hidden = torch.cat([self.user_emb(users), user_genres], dim=-1)
        return F.normalize(self.user_mlp(hidden), dim=-1)

    def item_vector(self, items: torch.Tensor, item_genres: torch.Tensor) -> torch.Tensor:
        hidden = torch.cat([self.item_emb(items), item_genres], dim=-1)
        return F.normalize(self.item_mlp(hidden), dim=-1)

    def forward(
        self,
        users: torch.Tensor,
        items: torch.Tensor,
        user_genres: torch.Tensor,
        all_item_genres: torch.Tensor,
    ) -> torch.Tensor:
        user_vec = self.user_vector(users, user_genres)
        item_vec = self.item_vector(items, all_item_genres[items])
        return (user_vec * item_vec).sum(dim=-1) * 10.0


@dataclass
class TowerBundle:
    model: TwoTower
    user_ids: list[int]
    movie_ids: list[int]
    genre_names: list[str]
    user_profiles: np.ndarray
    item_genres: np.ndarray
    _item_vectors: np.ndarray | None = None

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": self.model.state_dict(),
                "user_ids": self.user_ids,
                "movie_ids": self.movie_ids,
                "genre_names": self.genre_names,
                "user_profiles": self.user_profiles,
                "item_genres": self.item_genres,
                "config": {
                    "n_users": len(self.user_ids),
                    "n_items": len(self.movie_ids),
                    "n_genres": len(self.genre_names),
                    "emb": self.model.user_emb.embedding_dim,
                    "hidden": self.model.user_mlp[0].out_features,
                    "out": self.model.user_mlp[-1].out_features,
                },
            },
            path,
        )

    @classmethod
    def load(cls, path: Path) -> "TowerBundle":
        try:
            blob = torch.load(path, map_location="cpu", weights_only=False)
        except TypeError:
            blob = torch.load(path, map_location="cpu")
        config = blob["config"]
        model = TwoTower(config["n_users"], config["n_items"], config["n_genres"], config["emb"], config["hidden"], config["out"])
        model.load_state_dict(blob["state_dict"])
        model.eval()
        return cls(
            model=model,
            user_ids=[int(user_id) for user_id in blob["user_ids"]],
            movie_ids=[int(movie_id) for movie_id in blob["movie_ids"]],
            genre_names=list(blob["genre_names"]),
            user_profiles=np.asarray(blob["user_profiles"], dtype=np.float32),
            item_genres=np.asarray(blob["item_genres"], dtype=np.float32),
        )

    def item_vectors(self) -> np.ndarray:
        if self._item_vectors is None:
            self.model.eval()
            with torch.no_grad():
                items = torch.arange(len(self.movie_ids))
                genres = torch.tensor(self.item_genres, dtype=torch.float32)
                vectors = self.model.item_vector(items, genres).cpu().numpy()
            self._item_vectors = vectors
        return self._item_vectors

    def scores_for_user(self, user_id: int) -> np.ndarray | None:
        try:
            user_index = self.user_ids.index(int(user_id))
        except ValueError:
            return None
        self.model.eval()
        with torch.no_grad():
            users = torch.tensor([user_index])
            genres = torch.tensor(self.user_profiles[user_index : user_index + 1], dtype=torch.float32)
            user_vec = self.model.user_vector(users, genres).cpu().numpy().ravel()
        return self.item_vectors() @ user_vec

    def scores_for_genres(self, genres: list[str]) -> np.ndarray:
        requested = {genre.strip() for genre in genres if genre and genre.strip()}
        columns = [index for index, name in enumerate(self.genre_names) if name in requested]
        vectors = self.item_vectors()
        if not columns:
            prototype = vectors.mean(axis=0)
        else:
            mask = self.item_genres[:, columns].sum(axis=1) > 0
            chosen = vectors[mask]
            prototype = chosen.mean(axis=0) if len(chosen) else vectors.mean(axis=0)
        norm = np.linalg.norm(prototype)
        if norm > 1e-12:
            prototype = prototype / norm
        return vectors @ prototype


def _user_profiles(
    ratings: pd.DataFrame,
    user_ids: list[int],
    movie_ids: list[int],
    item_genres: np.ndarray,
) -> np.ndarray:
    uid_to_idx = {user_id: index for index, user_id in enumerate(user_ids)}
    mid_to_idx = {movie_id: index for index, movie_id in enumerate(movie_ids)}
    profiles = np.zeros((len(user_ids), item_genres.shape[1]), dtype=np.float32)
    for user_id, group in ratings.groupby("userId"):
        user_index = uid_to_idx.get(int(user_id))
        if user_index is None:
            continue
        liked = group[group["rating"] >= 4.0]
        used = liked if len(liked) else group
        vectors = []
        weights = []
        for movie_id, rating in zip(used["movieId"], used["rating"]):
            item_index = mid_to_idx.get(int(movie_id))
            if item_index is None:
                continue
            vectors.append(item_genres[item_index])
            weights.append(float(rating))
        if not vectors:
            continue
        weight = np.asarray(weights, dtype=np.float32)
        weight = weight / weight.sum()
        profiles[user_index] = np.average(np.stack(vectors), axis=0, weights=weight)
    return profiles


def train_two_tower(
    movies: pd.DataFrame,
    ratings: pd.DataFrame,
    movie_ids: list[int],
    epochs: int = 5,
    n_neg: int = 4,
    batch_size: int = 4096,
    lr: float = 1e-2,
    seed: int = 42,
    emb: int = 32,
    hidden: int = 64,
    out: int = 32,
) -> TowerBundle:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    user_ids = sorted(int(user_id) for user_id in ratings["userId"].unique())
    ordered_movies = [int(movie_id) for movie_id in movie_ids]
    genre_names = collect_genres(movies)
    if not genre_names:
        genre_names = ["Unknown"]
    genres = item_genre_matrix(movies, ordered_movies, genre_names)
    profiles = _user_profiles(ratings, user_ids, ordered_movies, genres)
    uid_to_idx = {user_id: index for index, user_id in enumerate(user_ids)}
    mid_to_idx = {movie_id: index for index, movie_id in enumerate(ordered_movies)}

    positives = ratings.loc[ratings["rating"] >= 4.0, ["userId", "movieId"]]
    user_index = positives["userId"].map(uid_to_idx)
    item_index = positives["movieId"].map(mid_to_idx)
    keep = user_index.notna() & item_index.notna()
    users_pos = user_index[keep].to_numpy(dtype=np.int64)
    items_pos = item_index[keep].to_numpy(dtype=np.int64)
    if len(users_pos) == 0:
        raise ValueError("Two-tower training needs at least one rating of 4 or higher.")

    repeat = 1 + n_neg
    users = np.repeat(users_pos, repeat)
    items = np.repeat(items_pos, repeat)
    labels = np.zeros(len(users), dtype=np.float32)
    labels[::repeat] = 1.0
    negative_slots = np.ones(len(users), dtype=bool)
    negative_slots[::repeat] = False
    items[negative_slots] = rng.integers(0, len(ordered_movies), size=int(negative_slots.sum()))

    model = TwoTower(len(user_ids), len(ordered_movies), len(genre_names), emb=emb, hidden=hidden, out=out)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss()
    user_genre_tensor = torch.tensor(profiles, dtype=torch.float32)
    item_genre_tensor = torch.tensor(genres, dtype=torch.float32)
    order = np.arange(len(users))

    model.train()
    for epoch in range(epochs):
        rng.shuffle(order)
        total_loss = 0.0
        steps = 0
        for start in range(0, len(order), batch_size):
            batch = order[start : start + batch_size]
            user_batch = torch.tensor(users[batch], dtype=torch.long)
            item_batch = torch.tensor(items[batch], dtype=torch.long)
            label_batch = torch.tensor(labels[batch], dtype=torch.float32)
            optimizer.zero_grad()
            logits = model(user_batch, item_batch, user_genre_tensor[user_batch], item_genre_tensor)
            loss = loss_fn(logits, label_batch)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item())
            steps += 1
        print(f"two-tower epoch {epoch + 1}/{epochs} loss={total_loss / max(steps, 1):.4f}")

    model.eval()
    return TowerBundle(
        model=model,
        user_ids=user_ids,
        movie_ids=ordered_movies,
        genre_names=genre_names,
        user_profiles=profiles,
        item_genres=genres,
    )
