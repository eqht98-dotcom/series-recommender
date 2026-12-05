"""
recommender.py
--------------
Two recommenders that share the same interface:

    model.fit(R)                      # R = rating matrix, 0 = not rated
    model.scores(u) -> np.ndarray     # one score per movie (higher = better)
    model.recommend(u, k) -> list     # top-k movie indices not yet rated

1. ContentBasedRecommender - match movie genres to the viewer's taste profile.
2. ItemCFRecommender       - item-based collaborative filtering
                             ("viewers who liked X also liked Y").
"""

import numpy as np


def cosine_matrix(A):
    """Cosine similarity between every pair of rows of A."""
    norms = np.linalg.norm(A, axis=1, keepdims=True)
    norms[norms == 0] = 1.0                      # avoid division by zero
    An = A / norms
    return An @ An.T


class BaseRecommender:
    def fit(self, R):
        self.R = R
        return self

    def scores(self, u):
        raise NotImplementedError

    def recommend(self, u, k=5):
        s = self.scores(u).astype(float).copy()
        s[self.R[u] > 0] = -np.inf               # never recommend a movie already rated
        order = np.argsort(-s, kind="stable")
        return [int(i) for i in order[:k] if np.isfinite(s[i])]


class ContentBasedRecommender(BaseRecommender):
    """
    Builds a taste profile for each viewer from the genres of the movies
    they rated, weighted by how much they liked each one (rating - their mean).
    A movie's score = cosine similarity between its genre vector and the profile.
    Works for a brand-new movie (no ratings yet) because it only needs genres.
    """

    def __init__(self, features):
        self.F = features

    def profile(self, u):
        r = self.R[u]
        rated = r > 0
        if not rated.any():
            return np.zeros(self.F.shape[1])
        w = r[rated] - r[rated].mean()           # liked > 0, disliked < 0
        if np.allclose(w, 0):
            w = np.ones_like(w)                  # all equal ratings: treat as liked
        return w @ self.F[rated]

    def scores(self, u):
        return self.scores_from_profile(self.profile(u))

    def scores_from_profile(self, p):
        """Also used for cold start: a new viewer sets their genre tastes."""
        Fn = self.F / np.linalg.norm(self.F, axis=1, keepdims=True)
        n = np.linalg.norm(p)
        if n == 0:
            return np.zeros(len(self.F))
        # round so movies with the same genres tie exactly (avoids float noise in ranking)
        return np.round(Fn @ (p / n), 10)

    def explain(self, u, j, top=2):
        """Why was movie j recommended? The genres it shares with the viewer's taste."""
        p = self.profile(u)
        shared = p * self.F[j]                   # positive where both are high
        return [int(t) for t in np.argsort(-shared)[:top] if shared[t] > 0]


class ItemCFRecommender(BaseRecommender):
    """
    Item-based collaborative filtering.
    1. Mean-centre each viewer's ratings (removes generous/strict bias).
    2. Similarity between two movies = cosine of their rating columns.
    3. Predicted score of movie j for viewer u =
           sum_i sim(j,i) * centred_rating(u,i)  /  sum_i |sim(j,i)|
       over the k most similar movies i that u has rated.
    """

    def __init__(self, neighbours=10):
        self.k = neighbours

    def fit(self, R):
        super().fit(R)
        rated = R > 0
        means = np.where(rated.any(axis=1),
                         R.sum(axis=1) / np.maximum(rated.sum(axis=1), 1), 0)
        self.C = np.where(rated, R - means[:, None], 0.0)   # centred ratings
        self.S = cosine_matrix(self.C.T)                    # movie x movie
        np.fill_diagonal(self.S, 0.0)
        return self

    def scores(self, u):
        rated = np.where(self.R[u] > 0)[0]
        if len(rated) == 0:
            return np.zeros(self.R.shape[1])
        sims = self.S[:, rated]                             # every movie x rated movies
        k = min(self.k, len(rated))
        # keep, for every movie, only its k most similar rated movies (k nearest neighbours)
        top = np.argpartition(-np.abs(sims), k - 1, axis=1)[:, :k]
        s_top = np.take_along_axis(sims, top, axis=1)
        c_top = self.C[u, rated][top]                       # the viewer's centred ratings of them
        denom = np.abs(s_top).sum(axis=1)
        num = (s_top * c_top).sum(axis=1)
        return np.divide(num, denom, out=np.zeros_like(num), where=denom > 0)

    def explain(self, u, j, top=2):
        """Why was movie j recommended? The liked movies most similar to it."""
        liked = np.where(self.R[u] >= 4)[0]
        if len(liked) == 0:
            return []
        sims = self.S[j, liked]
        return [int(liked[i]) for i in np.argsort(-sims)[:top] if sims[i] > 0]
