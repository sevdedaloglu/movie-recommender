from recsys.metrics import intra_list_diversity, precision_recall_ndcg
from recsys.two_tower import TowerBundle


def test_perfect_ranking_metrics():
    precision, recall, ndcg = precision_recall_ndcg([1, 2, 3, 9], {1, 2, 3}, k=3)
    assert precision == 1
    assert recall == 1
    assert ndcg == 1


def test_diversity_is_higher_for_unrelated_genres():
    mixed = intra_list_diversity([{"Action"}, {"Comedy"}])
    same = intra_list_diversity([{"Action"}, {"Action"}])
    assert mixed > same


def test_content_neighbor_is_the_other_action_adventure(tiny_engine):
    result = tiny_engine.recommend_for_movie("content", 1, k=2)
    assert result.items[0].movie_id == 2
    assert all(item.movie_id != 1 for item in result.items)


def test_user_collaborative_finds_the_neighbor_movie(tiny_engine):
    result = tiny_engine.recommend_for_user("user", 1, k=3)
    assert 3 in [item.movie_id for item in result.items]
    assert 1 not in [item.movie_id for item in result.items]


def test_item_neighbor_and_same_genre(tiny_engine):
    similar = tiny_engine.recommend_for_movie("item", 1, k=2)
    assert similar.items[0].movie_id == 2
    shelf = tiny_engine.recommend_for_movie("same_genre", 1, k=2)
    assert shelf.items[0].movie_id == 2


def test_also_liked_and_recent(tiny_engine):
    also = tiny_engine.recommend_for_movie("also_liked", 1, k=2)
    assert also.items[0].movie_id == 2
    recent = tiny_engine.recommend_for_user("recent", 1, k=3)
    assert recent.items[0].movie_id == 6
    because = tiny_engine.recommend_for_user("because_recent", 1, k=3)
    assert 1 not in result_ids(because)
    assert 3 in result_ids(because)


def test_unknown_user_falls_back_to_popularity(tiny_engine):
    result = tiny_engine.recommend_for_user("hybrid", 99, k=3)
    assert result.fallback == "popularity"
    assert result.items
    assert result.items[0].movie_id != 6


def test_onboarding_stays_inside_the_requested_genre(tiny_engine):
    result = tiny_engine.recommend_onboarding(["Comedy"], k=2)
    assert result.items
    assert all("Comedy" in item.genres for item in result.items)


def test_two_tower_roundtrip_and_fallback(tiny_engine, tmp_path):
    path = tmp_path / "two_tower.pt"
    tiny_engine.tower.save(path)
    loaded = TowerBundle.load(path)
    scores = loaded.scores_for_user(1)
    assert scores is not None and len(scores) == 6
    tiny_engine.tower = None
    fallback = tiny_engine.recommend_for_user("two_tower", 1, k=2)
    assert fallback.fallback == "popularity"


def test_unknown_movie(tiny_engine):
    from recsys.engine import UnknownMovie

    try:
        tiny_engine.recommend_for_movie("content", 404, k=2)
    except UnknownMovie:
        return
    raise AssertionError("expected UnknownMovie")


def result_ids(result):
    return [item.movie_id for item in result.items]
