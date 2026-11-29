"""Compare the recommenders offline.

For each user: train on their earlier ratings, recommend 10 movies, and check
against the movies they actually watched AND liked (>= 4 stars) later.

Metrics
- Precision@10: of the 10 recommended, how many were later liked
- Recall@10:    of the movies later liked, how many we recommended
- Coverage:     share of the catalogue that ever gets recommended to anyone
                (low coverage = everyone gets the same blockbusters)
- Novelty:      how un-popular the recommendations are (higher = less obvious)

Usage:  python -m src.evaluate
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import load, temporal_split
from src.recommenders import ALL

OUT = Path(__file__).resolve().parent.parent / "results"


def evaluate(model, train, test, n=10, like_threshold=4.0):
    liked_later = test[test["rating"] >= like_threshold].groupby("userId")["movieId"].apply(set)
    history = train.groupby("userId").apply(lambda d: dict(zip(d["movieId"], d["rating"])),
                                            include_groups=False)
    pop = train.groupby("movieId").size()
    n_users = train["userId"].nunique()
    precisions, recalls, novelty, shown = [], [], [], set()
    for user, relevant in liked_later.items():
        if user not in history:
            continue
        recs = model.recommend(history[user], n)
        hits = len(set(recs) & relevant)
        precisions.append(hits / n)
        recalls.append(hits / len(relevant))
        novelty += [-np.log2(pop.get(m, 1) / n_users) for m in recs]
        shown.update(recs)
    if not precisions:
        raise ValueError("No test users with liked movies; check the split / threshold.")
    return {
        "precision@10": round(float(np.mean(precisions)), 4),
        "recall@10": round(float(np.mean(recalls)), 4),
        "coverage": round(len(shown) / train["movieId"].nunique(), 4),
        "novelty": round(float(np.mean(novelty)), 2),
        "users_evaluated": len(precisions),
    }


def main(ratings=None, movies=None):
    if ratings is None:
        ratings, movies = load()
    train, test = temporal_split(ratings)
    print(f"train {len(train)} ratings | test {len(test)} ratings | "
          f"{train['userId'].nunique()} users\n")
    results = {}
    for cls in ALL:
        model = cls().fit(train, movies)
        results[cls.name] = evaluate(model, train, test)
        print(f"{cls.name:28s} {results[cls.name]}")
    OUT.mkdir(exist_ok=True)
    (OUT / "metrics.json").write_text(json.dumps(results, indent=2))
    print(f"\nSaved {OUT / 'metrics.json'}")
    return results


if __name__ == "__main__":
    main()
