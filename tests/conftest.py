import pandas as pd
import pytest

from recsys.engine import RecommendationEngine


@pytest.fixture
def tiny_engine() -> RecommendationEngine:
    movies = pd.DataFrame(
        {
            "movieId": [1, 2, 3, 4, 5, 6],
            "title": ["Alpha", "Bravo", "Charlie", "Delta", "Echo", "Foxtrot"],
            "genres": [
                "Action|Adventure",
                "Action|Adventure",
                "Action|Sci-Fi",
                "Comedy",
                "Comedy|Romance",
                "Drama",
            ],
        }
    )
    ratings = pd.DataFrame(
        {
            "userId": [1, 1, 1, 2, 2, 2, 3, 3],
            "movieId": [1, 2, 6, 1, 2, 3, 4, 5],
            "rating": [5.0, 5.0, 1.0, 5.0, 4.5, 5.0, 5.0, 4.5],
            "timestamp": [1, 2, 8, 1, 2, 3, 1, 2],
        }
    )
    tags = pd.DataFrame(
        {
            "userId": [1, 3],
            "movieId": [1, 4],
            "tag": ["hero", "funny"],
            "timestamp": [1, 1],
        }
    )
    return RecommendationEngine().fit(
        movies,
        ratings,
        tags,
        train_tower=True,
        tower_epochs=2,
        tower_emb=8,
        tower_negatives=1,
        tower_batch_size=16,
    )
