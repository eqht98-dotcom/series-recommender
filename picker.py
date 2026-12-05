"""
Movie Picker — CSC 387 project
Pick the genres you like and get 10 movies to watch.

How it decides (content-based filtering):
  1. match = shared genres / genres you picked - 5 % for every extra genre.
     You pick Action, Crime, Drama:
       The Dark Knight (Action, Crime, Drama)            -> 3/3        = 100 %
       Fight Club      (Action, Crime, Drama, Thriller)  -> 3/3 - 5 %  =  95 %
  2. Well-known movies (rated by 20+ people) come first, then higher match,
     then higher average rating.
  3. Hidden movies are skipped.

Data: MovieLens "ml-latest-small" (GroupLens Research, University of Minnesota).
"""

import csv
import os
from collections import defaultdict

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ml-latest-small")
WELL_KNOWN = 20       # movies rated by 20+ people count as well-known
EXTRA_PENALTY = 0.05  # 5 % off for every genre the user did not pick
TOP_N = 10            # number of suggestions

GENRES = ["Action", "Adventure", "Animation", "Children", "Comedy", "Crime",
          "Documentary", "Drama", "Fantasy", "Film-Noir", "Horror", "Musical",
          "Mystery", "Romance", "Sci-Fi", "Thriller", "War", "Western"]


def clean_title(raw):
    """'Matrix, The (1999)' -> ('The Matrix', 1999)."""
    raw = raw.strip()
    year = None
    if raw.endswith(")") and raw[-6:-5] == "(" and raw[-5:-1].isdigit():
        year = int(raw[-5:-1])
        raw = raw[:-7].strip()
    while raw.endswith(")") and " (" in raw:          # drop alternative titles
        raw = raw[: raw.rfind(" (")].strip()
    for article in ("The", "A", "An", "Les", "La", "Le", "Il", "Das", "Die", "El"):
        if raw.endswith(", " + article):
            raw = article + " " + raw[: -len(article) - 2]
            break
    return raw, year


def load_movies():
    """Return every rated movie as a dictionary."""
    total, count = defaultdict(float), defaultdict(int)
    with open(os.path.join(DATA_DIR, "ratings.csv"), encoding="utf-8") as f:
        for row in csv.DictReader(f):
            total[row["movieId"]] += float(row["rating"])
            count[row["movieId"]] += 1

    with open(os.path.join(DATA_DIR, "links.csv"), encoding="utf-8") as f:
        imdb = {row["movieId"]: "tt" + row["imdbId"] for row in csv.DictReader(f)}

    movies = []
    with open(os.path.join(DATA_DIR, "movies.csv"), encoding="utf-8") as f:
        for row in csv.DictReader(f):
            mid = row["movieId"]
            genres = [g for g in row["genres"].split("|") if g in GENRES]
            if count[mid] == 0 or not genres:
                continue
            title, year = clean_title(row["title"])
            movies.append({"id": int(mid), "title": title, "year": year, "genres": genres,
                           "rating": round(total[mid] / count[mid], 2),  # average stars
                           "votes": count[mid],                          # number of ratings
                           "imdb": imdb[mid]})
    return movies


def match(movie, liked):
    """Share of the user's genres the movie has, minus 5 % per extra genre."""
    shared = len(set(movie["genres"]) & set(liked))
    extra = len(movie["genres"]) - shared
    return max(0.0, shared / len(liked) - EXTRA_PENALTY * extra)


def recommend(movies, liked, hidden=()):
    """Top 10 movies that share at least one genre with the user."""
    picks = [(match(m, liked), m) for m in movies
             if m["id"] not in hidden and set(m["genres"]) & set(liked)]
    picks.sort(key=lambda p: (p[1]["votes"] < WELL_KNOWN, -p[0], -p[1]["rating"],
                              -p[1]["votes"], p[1]["title"]))
    return picks[:TOP_N]


if __name__ == "__main__":
    movies = load_movies()
    for i, g in enumerate(GENRES, 1):
        print(f"{i:2}. {g}")
    numbers = input("Genres you like (e.g. 6 13 1): ").split()
    liked = [GENRES[int(n) - 1] for n in numbers if n.isdigit() and 1 <= int(n) <= 18]
    for i, (score, m) in enumerate(recommend(movies, liked), 1):
        print(f"{i:2}. {m['title']} ({m['year']})  match {score:.0%}  ★ {m['rating']:.1f}")
