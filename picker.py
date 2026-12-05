"""
Movie Picker — CSC 387 project
==============================

Pick the genres you like and get 10 movies to watch.

How it decides (the "AI" part, a simple content-based match):
  1. Every movie has a list of genres, e.g. Crime | Mystery | Thriller.
  2. Match = how many of YOUR genres the movie has, divided by how many
     genres you picked, minus 5 % for every extra genre you did not pick.
     You pick Action + Crime + Drama:
       The Dark Knight  (Action | Crime | Drama)             -> 3/3        = 100 %
       Fight Club       (Action | Crime | Drama | Thriller)  -> 3/3 - 5 %  =  95 %
     The penalty is small on purpose, so a strong movie with many genres
     is not pushed far down.
  3. Well-known movies (rated by at least WELL_KNOWN people) come first, so
     a movie with a single 5-star rating can't jump to the top.  Within each
     group, movies are sorted by match, and when two tie, the higher average
     star rating wins.  Movies that share no genre with you are dropped.
  4. Movies you hid ("not for me" / already watched) never come back.

Data: MovieLens "ml-latest-small" (GroupLens Research, University of
Minnesota).  We keep movies rated by at least MIN_RATINGS people, and put
well-known movies first, so one lucky 5-star rating cannot push an unknown
movie to the top.
"""

import csv
import os
from collections import defaultdict

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ml-latest-small")
MIN_RATINGS = 1       # every movie that at least one person rated is shown
WELL_KNOWN = 20       # movies rated by this many people count as well-known
TOP_N = 10            # how many movies we suggest
EXTRA_PENALTY = 0.05  # 5 % off for every genre the movie has that the user did not pick

# The genres a user can pick (MovieLens names; "IMAX" is a screen format, not a genre)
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
    # drop a trailing alternative title: 'Amelie (Fabuleux destin d'Amélie Poulain, Le)' -> 'Amelie'
    while raw.endswith(")") and " (" in raw:
        raw = raw[: raw.rfind(" (")].strip()
    for article in ("The", "A", "An", "Les", "La", "Le", "Il", "Das", "Die", "El"):
        suffix = ", " + article
        if raw.endswith(suffix):
            raw = article + " " + raw[: -len(suffix)]
            break
    return raw, year


def load_movies(min_ratings=MIN_RATINGS):
    """Read the MovieLens files and return a list of movie dictionaries."""
    # 1) add up the ratings of every movie
    total = defaultdict(float)
    count = defaultdict(int)
    with open(os.path.join(DATA_DIR, "ratings.csv"), newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            mid = int(row["movieId"])
            total[mid] += float(row["rating"])
            count[mid] += 1

    # 2) IMDb ids, used by the website to look up cast, director and story source
    imdb = {}
    with open(os.path.join(DATA_DIR, "links.csv"), newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            imdb[int(row["movieId"])] = "tt" + row["imdbId"]

    # 3) titles and genres
    movies = []
    with open(os.path.join(DATA_DIR, "movies.csv"), newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            mid = int(row["movieId"])
            if count[mid] < min_ratings:
                continue
            genres = [g for g in row["genres"].split("|") if g in GENRES]
            if not genres:
                continue
            title, year = clean_title(row["title"])
            movies.append({
                "id": mid,
                "title": title,
                "year": year,
                "genres": genres,
                "rating": round(total[mid] / count[mid], 2),   # average stars, out of 5
                "votes": count[mid],                            # how many people rated it
                "imdb": imdb.get(mid, ""),
            })
    return movies


def match(movie, liked, penalty=EXTRA_PENALTY):
    """Share of the user's genres the movie has, minus 5 % per extra genre (0.0 to 1.0).
    A movie with none of the user's genres scores 0 and is never shown."""
    if not liked:
        return 0.0
    shared = len(set(movie["genres"]) & set(liked))
    if shared == 0:
        return 0.0
    extra = len(movie["genres"]) - shared
    return max(0.0, shared / len(liked) - penalty * extra)


def recommend(movies, liked, hidden=(), n=TOP_N, penalty=EXTRA_PENALTY):
    """Return the top-n movies for the liked genres, skipping hidden movie ids."""
    hidden = set(hidden)
    scored = []
    for m in movies:
        if m["id"] in hidden:
            continue
        s = match(m, liked, penalty)
        if s > 0 or set(m["genres"]) & set(liked):
            scored.append((s, m))
    # well-known movies first; then best match -> higher rating -> more ratings -> title
    scored.sort(key=lambda sm: (sm[1]["votes"] < WELL_KNOWN, -sm[0], -sm[1]["rating"],
                                -sm[1]["votes"], sm[1]["title"]))
    return scored[:n]


def main():
    movies = load_movies()
    print(f"Movie Picker — {len(movies)} movies\n")
    for i, g in enumerate(GENRES, 1):
        print(f"{i:2}. {g}")
    picked = input("\nType the numbers of the genres you like (e.g. 6 13 1): ").split()
    liked = [GENRES[int(p) - 1] for p in picked if p.isdigit() and 1 <= int(p) <= len(GENRES)]
    if not liked:
        print("No genres picked.")
        return

    hidden = set()
    while True:
        recs = recommend(movies, liked, hidden)
        print(f"\nTop {len(recs)} for: {', '.join(liked)}")
        for i, (s, m) in enumerate(recs, 1):
            print(f"{i:2}. {m['title']} ({m['year']})  match {s:.0%}  "
                  f"★ {m['rating']:.1f} from {m['votes']} people  [{', '.join(m['genres'])}]")
        cmd = input("\nType x and a number to hide a movie (e.g. x 3), or Enter to quit: ").split()
        if len(cmd) == 2 and cmd[0].lower() == "x" and cmd[1].isdigit() and 1 <= int(cmd[1]) <= len(recs):
            hidden.add(recs[int(cmd[1]) - 1][1]["id"])
        else:
            break


if __name__ == "__main__":
    main()
