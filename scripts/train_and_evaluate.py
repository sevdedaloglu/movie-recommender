"""Fit every model on a time-based holdout, write metrics, then save a full-data two-tower."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from recsys.data import DATA_DIR, METRICS_PATH, TOWER_PATH, load_movielens, time_split
from recsys.engine import RecommendationEngine
from recsys.metrics import intra_list_diversity, novelty, precision_recall_ndcg, rmse
from recsys.two_tower import train_two_tower
from scripts.download_data import main as download_main

K = 10
STRATEGIES = [
    "popular",
    "because_recent",
    "also_liked",
    "content",
    "item",
    "user",
    "two_tower",
    "hybrid",
]


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def evaluate(engine: RecommendationEngine, test) -> dict:
    relevant: dict[int, set[int]] = {}
    for user_id, group in test.groupby("userId"):
        liked = [int(movie_id) for movie_id in group.loc[group["rating"] >= 4.0, "movieId"].tolist()]
        if liked:
            relevant[int(user_id)] = set(liked)

    popularity = engine.heuristics.popularity_fraction(max(len(engine.seen), 1))
    genre_sets = engine.heuristics.genre_sets
    report: dict[str, dict] = {}
    for strategy in STRATEGIES:
        print(f"Evaluating {strategy} on {len(relevant)} users...")
        precisions: list[float] = []
        recalls: list[float] = []
        ndcgs: list[float] = []
        diversities: list[float] = []
        novelties: list[float] = []
        covered: set[int] = set()
        for user_id, liked in relevant.items():
            result = engine.recommend_for_user(strategy, user_id, k=K)
            recommended = [item.movie_id for item in result.items]
            scored = precision_recall_ndcg(recommended, liked, K)
            if scored is None:
                continue
            precision, recall, ndcg = scored
            precisions.append(precision)
            recalls.append(recall)
            ndcgs.append(ndcg)
            diversities.append(intra_list_diversity([genre_sets.get(movie_id, set()) for movie_id in recommended]))
            novelties.append(novelty(recommended, popularity))
            covered.update(recommended)
        report[strategy] = {
            "precision_at_10": _mean(precisions),
            "recall_at_10": _mean(recalls),
            "ndcg_at_10": _mean(ndcgs),
            "diversity": _mean(diversities),
            "novelty": _mean(novelties),
            "coverage": len(covered) / max(len(engine.movie_ids), 1),
            "users": len(precisions),
        }
        print(
            f"  P@10={report[strategy]['precision_at_10']:.4f} "
            f"R@10={report[strategy]['recall_at_10']:.4f} "
            f"nDCG@10={report[strategy]['ndcg_at_10']:.4f}"
        )
    return {"k": K, "users_evaluated": len(relevant), "models": report}


def rating_rmse(engine: RecommendationEngine, test) -> dict:
    output = {}
    for name, model in (("item_cf", engine.item_cf), ("user_cf", engine.user_cf)):
        print(f"Computing RMSE for {name}...")
        pairs = []
        for row in test.itertuples(index=False):
            predicted = model.predict_rating(int(row.userId), int(row.movieId))
            if predicted is not None:
                pairs.append((float(predicted), float(row.rating)))
        score = rmse(pairs)
        output[name] = {"rmse": score, "predictions": len(pairs), "test_rows": int(len(test))}
        print(f"  RMSE={score} on {len(pairs)} rows")
    return output


def main() -> None:
    download_main()
    movies, ratings, tags = load_movielens(DATA_DIR)
    train, test = time_split(ratings)
    print(f"Train rows={len(train)} test rows={len(test)}")
    engine = RecommendationEngine().fit(
        movies,
        train,
        tags,
        train_tower=True,
        tower_epochs=5,
        tower_batch_size=4096,
    )
    metrics = evaluate(engine, test)
    metrics["rmse"] = rating_rmse(engine, test)
    metrics["split"] = {
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "movies": int(len(movies)),
        "users": int(ratings["userId"].nunique()),
        "ratings": int(len(ratings)),
    }
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Wrote {METRICS_PATH}")

    print("Refitting two-tower on all ratings for the API checkpoint...")
    bundle = train_two_tower(movies, ratings, [int(movie_id) for movie_id in movies["movieId"].tolist()], epochs=5)
    bundle.save(TOWER_PATH)
    print(f"Wrote {TOWER_PATH}")


if __name__ == "__main__":
    main()
