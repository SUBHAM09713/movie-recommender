"""Tests on a small synthetic MovieLens-like dataset with two clear taste groups."""

import numpy as np
import pandas as pd
import pytest

from src.data import temporal_split
from src.evaluate import evaluate, main
from src.recommenders import ALL, ContentBased, ItemCF, MatrixFactorization, Popularity

ACTION = list(range(1, 21))      # movieIds 1-20 are action
ROMANCE = list(range(21, 41))    # 21-40 romance


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    movies = pd.DataFrame({
        "movieId": ACTION + ROMANCE,
        "title": [f"Movie {i} (2000)" for i in ACTION + ROMANCE],
        "genres": ["Action|Thriller"] * 20 + ["Romance|Drama"] * 20,
        "tags": [""] * 40, "year": [2000.0] * 40,
    })
    rows, t = [], 0
    for user in range(1, 61):
        fan_of = ACTION if user <= 30 else ROMANCE
        other = ROMANCE if user <= 30 else ACTION
        for m in rng.choice(fan_of, 15, replace=False):
            rows.append((user, m, rng.choice([4.0, 4.5, 5.0]), t)); t += 1
        for m in rng.choice(other, 5, replace=False):
            rows.append((user, m, rng.choice([1.0, 1.5, 2.0]), t)); t += 1
    ratings = pd.DataFrame(rows, columns=["userId", "movieId", "rating", "timestamp"])
    ratings["timestamp"] = rng.permutation(len(ratings))   # likes and dislikes mixed over time
    return ratings, movies


def test_temporal_split_keeps_order(data):
    ratings, _ = data
    train, test = temporal_split(ratings)
    assert len(test) / len(ratings) == pytest.approx(0.2, abs=0.02)
    last_train = train.groupby("userId")["timestamp"].max()
    first_test = test.groupby("userId")["timestamp"].min()
    assert (last_train < first_test).all()


@pytest.mark.parametrize("cls", [ContentBased, ItemCF, MatrixFactorization])
def test_action_fan_gets_action_movies(cls, data):
    ratings, movies = data
    if cls is ItemCF:
        model = cls().fit(ratings, movies, min_ratings=3)
    elif cls is MatrixFactorization:
        # The toy data has 2 taste groups and only 40 movies. With k close to the
        # number of movies, SVD would just reproduce the rating matrix instead of
        # learning the groups, so use k=2 here (the real data uses k=40 of ~9k movies).
        model = cls(k=2).fit(ratings, movies)
    else:
        model = cls().fit(ratings, movies)
    liked = {1: 5.0, 2: 4.5, 3: 5.0, 25: 1.0}
    recs = model.recommend(liked, n=5)
    assert len(recs) == 5 and not set(recs) & set(liked)
    assert sum(m in ACTION for m in recs) >= 4, recs


def test_popularity_excludes_seen(data):
    ratings, movies = data
    model = Popularity().fit(ratings, movies)
    top = model.recommend({}, 3)
    assert top[0] not in model.recommend({top[0]: 5.0}, 3)


def test_evaluation_runs_and_personalised_beats_popularity(data, monkeypatch, tmp_path):
    import src.evaluate as ev
    monkeypatch.setattr(ev, "OUT", tmp_path)
    ratings, movies = data
    res = main(ratings, movies)
    assert set(res) == {cls.name for cls in ALL}
    assert res["Item-based CF"]["precision@10"] >= res["Popularity"]["precision@10"]
    assert (tmp_path / "metrics.json").exists()
