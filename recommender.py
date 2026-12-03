"""
recommender.py
--------------
Two recommenders that share the same interface:

    model.fit(R)                      # R = rating matrix, 0 = not watched
    model.scores(u) -> np.ndarray     # one score per series (higher = better)
    model.recommend(u, k) -> list     # top-k series indices not yet watched

1. ContentBasedRecommender - match series genres to the viewer's taste profile.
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
        s[self.R[u] > 0] = -np.inf               # never recommend a series already watched
        order = np.argsort(-s, kind="stable")
        return [int(i) for i in order[:k] if np.isfinite(s[i])]


class ContentBasedRecommender(BaseRecommender):
    """
    Builds a taste profile for each viewer from the genres of the series
    they rated, weighted by how much they liked each one (rating - their mean).
    A series' score = cosine similarity between its genre vector and the profile.
    Works for a brand-new series (no ratings yet) because it only needs genres.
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
        return Fn @ (p / n) if n > 0 else np.zeros(len(self.F))

    def explain(self, u, j, top=2):
        """Why was series j recommended? The genres it shares with the viewer's taste."""
        p = self.profile(u)
        shared = p * self.F[j]                   # positive where both are high
        return [int(t) for t in np.argsort(-shared)[:top] if shared[t] > 0]


class ItemCFRecommender(BaseRecommender):
    """
    Item-based collaborative filtering.
    1. Mean-centre each viewer's ratings (removes generous/strict bias).
    2. Similarity between two series = cosine of their rating columns.
    3. Predicted score of series j for viewer u =
           sum_i sim(j,i) * centred_rating(u,i)  /  sum_i |sim(j,i)|
       over the k most similar series i that u has rated.
    """

    def __init__(self, neighbours=10):
        self.k = neighbours

    def fit(self, R):
        super().fit(R)
        rated = R > 0
        means = np.where(rated.any(axis=1),
                         R.sum(axis=1) / np.maximum(rated.sum(axis=1), 1), 0)
        self.C = np.where(rated, R - means[:, None], 0.0)   # centred ratings
        self.S = cosine_matrix(self.C.T)                    # series x series
        np.fill_diagonal(self.S, 0.0)
        return self

    def scores(self, u):
        rated = np.where(self.R[u] > 0)[0]
        out = np.zeros(self.R.shape[1])
        if len(rated) == 0:
            return out
        for j in range(self.R.shape[1]):
            sims = self.S[j, rated]
            top = np.argsort(-np.abs(sims))[: self.k]       # k nearest neighbours
            denom = np.abs(sims[top]).sum()
            if denom > 0:
                out[j] = sims[top] @ self.C[u, rated[top]] / denom
        return out

    def explain(self, u, j, top=2):
        """Why was series j recommended? The liked series most similar to it."""
        liked = np.where(self.R[u] >= 4)[0]
        if len(liked) == 0:
            return []
        sims = self.S[j, liked]
        return [int(liked[i]) for i in np.argsort(-sims)[:top] if sims[i] > 0]
