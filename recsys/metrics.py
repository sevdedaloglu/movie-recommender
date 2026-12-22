"""Offline ranking metrics and the proxies we can compute without production logs."""

from __future__ import annotations

import math


def precision_recall_ndcg(
    recommended: list[int], relevant: set[int], k: int
) -> tuple[float, float, float] | None:
    if not relevant:
        return None
    top = recommended[:k]
    hits = [1.0 if movie_id in relevant else 0.0 for movie_id in top]
    precision = sum(hits) / k
    recall = sum(hits) / len(relevant)
    dcg = sum(hit / math.log2(rank + 2) for rank, hit in enumerate(hits))
    ideal_hits = min(k, len(relevant))
    ideal = sum(1.0 / math.log2(rank + 2) for rank in range(ideal_hits))
    ndcg = dcg / ideal if ideal else 0.0
    return precision, recall, ndcg


def intra_list_diversity(genre_sets: list[set[str]]) -> float:
    """Mean pairwise Jaccard distance. Higher means the list is less repetitive."""
    if len(genre_sets) < 2:
        return 0.0
    total = 0.0
    pairs = 0
    for left in range(len(genre_sets)):
        for right in range(left + 1, len(genre_sets)):
            a = genre_sets[left]
            b = genre_sets[right]
            union = a | b
            if not union:
                distance = 0.0
            else:
                distance = 1.0 - (len(a & b) / len(union))
            total += distance
            pairs += 1
    return total / pairs


def novelty(movie_ids: list[int], popularity_fraction: dict[int, float]) -> float:
    """Mean self-information. Obscure titles raise the score."""
    if not movie_ids:
        return 0.0
    total = 0.0
    for movie_id in movie_ids:
        fraction = max(popularity_fraction.get(int(movie_id), 1e-12), 1e-12)
        total += -math.log2(fraction)
    return total / len(movie_ids)


def rmse(pairs: list[tuple[float, float]]) -> float | None:
    if not pairs:
        return None
    total = sum((predicted - actual) ** 2 for predicted, actual in pairs)
    return math.sqrt(total / len(pairs))
