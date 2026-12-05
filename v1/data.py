"""
data.py
-------
Loads the MovieLens "ml-latest-small" dataset: real ratings given by real
people to movies (GroupLens Research, University of Minnesota).

    F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets:
    History and Context. ACM Transactions on Interactive Intelligent Systems
    (TiiS) 5, 4: 19:1-19:19. https://doi.org/10.1145/2827872

Download it from https://grouplens.org/datasets/movielens/ and unzip it so
that the folder "ml-latest-small" sits in the folder above this one.

To keep the problem small and the ratings dense enough to learn from, we keep
  * movies rated by at least MIN_MOVIE_RATINGS people, and
  * viewers who rated at least MIN_USER_RATINGS of those movies.
Viewer IDs are the original MovieLens userIds, so "viewer 10" is real user 10.
"""

import csv
import os
from collections import Counter

import numpy as np

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "ml-latest-small")
MIN_MOVIE_RATINGS = 50
MIN_USER_RATINGS = 10

# MovieLens genres. "IMAX" is a screen format, not a genre, so we leave it out.
TAGS = ["Action", "Adventure", "Animation", "Children", "Comedy", "Crime",
        "Documentary", "Drama", "Fantasy", "Film-Noir", "Horror", "Musical",
        "Mystery", "Romance", "Sci-Fi", "Thriller", "War", "Western"]


def _read_csv(name):
    path = os.path.join(DATA_DIR, name)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} not found. Download ml-latest-small.zip from "
            "https://grouplens.org/datasets/movielens/ and unzip it next to data.py.")
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_data():
    """
    Returns a dict with:
      R        (num_viewers x num_movies) ratings 0.5-5.0, 0 = not rated
      F        (num_movies x num_genres) 1 if the movie has that genre
      user_ids original MovieLens userId of each row of R
      movies   list of (movieId, title, [genres]) for each column of R
    """
    ratings = _read_csv("ratings.csv")
    movies = {int(m["movieId"]): (m["title"], m["genres"].split("|"))
              for m in _read_csv("movies.csv")}

    # 1. Keep popular movies (enough ratings to compare them).
    counts = Counter(int(r["movieId"]) for r in ratings)
    keep_movies = sorted(m for m, c in counts.items() if c >= MIN_MOVIE_RATINGS)
    col = {m: j for j, m in enumerate(keep_movies)}
    ratings = [r for r in ratings if int(r["movieId"]) in col]

    # 2. Keep viewers with enough ratings among those movies.
    ucounts = Counter(int(r["userId"]) for r in ratings)
    user_ids = sorted(u for u, c in ucounts.items() if c >= MIN_USER_RATINGS)
    row = {u: i for i, u in enumerate(user_ids)}

    R = np.zeros((len(user_ids), len(keep_movies)))
    for r in ratings:
        u = int(r["userId"])
        if u in row:
            R[row[u], col[int(r["movieId"])]] = float(r["rating"])

    F = np.zeros((len(keep_movies), len(TAGS)))
    for j, m in enumerate(keep_movies):
        for g in movies[m][1]:
            if g in TAGS:
                F[j, TAGS.index(g)] = 1.0

    return {"R": R, "F": F, "user_ids": user_ids,
            "movies": [(m, movies[m][0], movies[m][1]) for m in keep_movies]}


def movie_label(data, j):
    """Human-readable title such as 'Toy Story (1995)'."""
    return data["movies"][j][1]
