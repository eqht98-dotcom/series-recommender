"""
Offline test of the Movie Picker on 610 real MovieLens viewers.

For each viewer:
  1. Hide 25 % of their ratings.
  2. Their 3 most-liked genres (from the other 75 %) stand in for the genres
     they would tick on the website.
  3. Ask for 10 movies, skipping movies they already rated.
  4. A hit = a hidden movie they rated 4 or more.
Averages are recomputed from the 75 % only, so the test never sees the hidden
ratings.  Repeated with 5 random splits.

Compared with: random movies from the same genres, and the most-rated
movies for everyone.
Run:  python evaluate.py   (no extra libraries, about a minute)
"""

import csv
import random
from collections import Counter, defaultdict

from picker import DATA_DIR, load_movies, recommend

movies = load_movies()
by_id = {m["id"]: m for m in movies}

ratings = defaultdict(list)                      # viewer -> [(movie id, stars)]
with open(DATA_DIR + "/ratings.csv", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        if int(row["movieId"]) in by_id:
            ratings[row["userId"]].append((int(row["movieId"]), float(row["rating"])))

methods = ["Movie Picker", "Random, same genres", "Most-rated for everyone"]
hits = {name: [] for name in methods}            # HitRate per split
fit = {name: [] for name in methods}             # share of suggestions with 2+ picked genres

for seed in range(5):
    rnd = random.Random(seed)
    train, test = {}, {}
    for viewer, items in ratings.items():
        items = items[:]
        rnd.shuffle(items)
        k = len(items) // 4
        test[viewer], train[viewer] = items[:k], items[k:]

    # averages and counts from the training ratings only
    total, count = Counter(), Counter()
    for items in train.values():
        for mid, stars in items:
            total[mid] += stars
            count[mid] += 1
    known = [dict(m, rating=round(total[m["id"]] / count[m["id"]], 2), votes=count[m["id"]])
             for m in movies if count[m["id"]]]
    popular = sorted(known, key=lambda m: -m["votes"])

    n, h, g = 0, Counter(), Counter()
    for viewer in ratings:
        liked_movies = [mid for mid, stars in train[viewer] if stars >= 4]
        relevant = {mid for mid, stars in test[viewer] if stars >= 4}
        if not liked_movies or not relevant:
            continue
        genre_count = Counter(gn for mid in liked_movies for gn in by_id[mid]["genres"])
        picks = [gn for gn, _ in genre_count.most_common(3)]
        seen = {mid for mid, _ in train[viewer]}

        same_genre = [m for m in known if m["id"] not in seen and set(m["genres"]) & set(picks)]
        lists = {
            "Movie Picker": [m for _, m in recommend(known, picks, seen)],
            "Random, same genres": rnd.sample(same_genre, min(10, len(same_genre))),
            "Most-rated for everyone": [m for m in popular if m["id"] not in seen][:10],
        }
        n += 1
        for name, recs in lists.items():
            h[name] += any(m["id"] in relevant for m in recs)
            g[name] += sum(len(set(m["genres"]) & set(picks)) >= 2 for m in recs) / len(recs)
    for name in methods:
        hits[name].append(h[name] / n)
        fit[name].append(g[name] / n)

print(f"{'Method':26} {'HitRate@10':>11} {'Genre fit':>10}")
for name in methods:
    print(f"{name:26} {sum(hits[name]) / 5:11.3f} {sum(fit[name]) / 5:10.0%}")
