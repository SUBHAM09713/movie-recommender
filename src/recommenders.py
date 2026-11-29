"""Four recommenders with the same interface, from simplest to most advanced.

Every model has:
    fit(ratings, movies)
    recommend(liked: dict[movieId -> rating], n=10) -> list[movieId]

`liked` is just a user's ratings, so the same code works for users in the
dataset and for a brand-new user picking movies in the app.
"""

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize


class Popularity:
    """Baseline: the best-rated movies overall, with a Bayesian average so a
    movie with one 5-star rating doesn't beat one with 300 ratings averaging 4.4."""
    name = "Popularity"

    def fit(self, ratings, movies, m: int = 20):
        s = ratings.groupby("movieId")["rating"].agg(["mean", "count"])
        c = ratings["rating"].mean()
        s["score"] = (s["count"] * s["mean"] + m * c) / (s["count"] + m)
        self.ranked = s.sort_values("score", ascending=False).index.to_numpy()
        return self

    def recommend(self, liked, n=10):
        return [m for m in self.ranked if m not in liked][:n]


class _ItemSpace:
    """Shared helper: map movieIds <-> row numbers."""

    def _index(self, ids):
        self.ids = np.asarray(ids)
        self.pos = {m: i for i, m in enumerate(self.ids)}

    def _profile(self, liked, centre: float = 3.0) -> np.ndarray:
        """A user as a weight per known movie: liked (>3.0) positive, disliked negative."""
        w = np.zeros(len(self.ids), dtype=np.float32)
        for m, r in liked.items():
            if m in self.pos:
                w[self.pos[m]] = r - centre
        return w

    def _top(self, scores, liked, n):
        scores = scores.copy()
        for m in liked:
            if m in self.pos:
                scores[self.pos[m]] = -np.inf
        best = np.argsort(-scores)[:n]
        return [self.ids[i] for i in best if np.isfinite(scores[i])]


class ContentBased(_ItemSpace):
    """'Movies like the ones you liked': TF-IDF on genres + user tags,
    then cosine similarity. Needs no other users, so it works for brand-new
    movies too, but it can only recommend more of the same."""
    name = "Content-based"

    def fit(self, ratings, movies):
        self._index(movies["movieId"])
        text = (movies["genres"].str.replace("|", " ").str.replace("-", "")
                + " " + movies["tags"]).fillna("")
        self.X = normalize(TfidfVectorizer(min_df=2).fit_transform(text))
        counts = ratings.groupby("movieId").size()
        self.prior = np.log1p(movies["movieId"].map(counts).fillna(0).to_numpy())
        return self

    def recommend(self, liked, n=10):
        w = self._profile(liked)
        profile = self.X.T @ w                       # weighted sum of liked movies' vectors
        scores = self.X @ profile
        scores = scores + 0.01 * self.prior          # tiny tie-break towards known movies
        return self._top(np.asarray(scores).ravel(), liked, n)


class ItemCF(_ItemSpace):
    """'People who liked X also liked Y': item-item collaborative filtering.
    Two movies are similar if the same users rate them similarly
    (cosine on mean-centred rating columns)."""
    name = "Item-based CF"

    def fit(self, ratings, movies, min_ratings: int = 10):
        counts = ratings.groupby("movieId").size()
        keep = counts[counts >= min_ratings].index      # too few ratings = noisy similarities
        r = ratings[ratings["movieId"].isin(keep)]
        self._index(np.sort(keep))
        users = {u: i for i, u in enumerate(r["userId"].unique())}
        centred = r["rating"] - r.groupby("userId")["rating"].transform("mean")
        M = csr_matrix((centred, (r["userId"].map(users), r["movieId"].map(self.pos))),
                       shape=(len(users), len(self.ids)))
        Mn = normalize(M, axis=0)
        self.S = (Mn.T @ Mn).toarray().astype(np.float32)
        np.fill_diagonal(self.S, 0)
        return self

    def recommend(self, liked, n=10):
        return self._top(self.S @ self._profile(liked), liked, n)


class MatrixFactorization(_ItemSpace):
    """Latent factors (SVD): squeeze the user x movie matrix into k hidden
    'taste' dimensions (e.g. action vs drama, mainstream vs indie), learned
    from the data. A new user is placed in that space from their ratings
    ("folding in"), then scored against every movie."""
    name = "Matrix factorization (SVD)"

    def __init__(self, k: int = 40):
        self.k = k

    def fit(self, ratings, movies, min_ratings: int = 5):
        counts = ratings.groupby("movieId").size()
        keep = counts[counts >= min_ratings].index
        r = ratings[ratings["movieId"].isin(keep)]
        self._index(np.sort(keep))
        users = {u: i for i, u in enumerate(r["userId"].unique())}
        centred = r["rating"] - r.groupby("userId")["rating"].transform("mean")
        M = csr_matrix((centred, (r["userId"].map(users), r["movieId"].map(self.pos))),
                       shape=(len(users), len(self.ids)))
        svd = TruncatedSVD(n_components=min(self.k, min(M.shape) - 1), random_state=42)
        svd.fit(M)
        self.V = svd.components_.T.astype(np.float32)       # movies x k
        return self

    def recommend(self, liked, n=10):
        w = self._profile(liked)
        user_vec = w @ self.V                                # fold the user into factor space
        return self._top(self.V @ user_vec, liked, n)


ALL = [Popularity, ContentBased, ItemCF, MatrixFactorization]
