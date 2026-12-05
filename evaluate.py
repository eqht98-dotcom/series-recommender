"""
Offline test of the Movie Picker on real MovieLens viewers.

Real viewers did not tick genres, so we simulate it:
  1. Hide 25 % of each viewer's ratings (the "future").
  2. From the other 75 %, take the 3 genres that appear most often in the
     movies the viewer liked (rated 4 or more).  These are "their picks".
  3. Ask the picker for 10 movies, skipping movies the viewer already rated
     in the 75 % (as if they had pressed X on them).
  4. A suggestion is a hit if it is one of the hidden movies the viewer
     rated 4 or more.

Averages and rating counts are recomputed from the 75 % only, so the test
never peeks at the hidden ratings.  We repeat with 5 random splits.

Compared:
  - Movie Picker with extra-genre penalty 0 %, 5 % (ours), 10 %, 20 %
  - Same genres, random order   (does the ranking help?)
  - Most-rated movies for everyone, ignoring genres (non-personal)

Metrics (top 10):
  HitRate  = share of viewers who got at least one hit
  Precision = share of the 10 suggestions that were hits
  Genre fit = share of suggestions that contain at least 2 of the 3 picked genres
Run:  python evaluate.py        (needs numpy; about half a minute)
"""

import csv
import json
import os
from collections import Counter, defaultdict

import numpy as np

from picker import DATA_DIR, GENRES, WELL_KNOWN, load_movies, recommend

TOP = 10
SEEDS = [0, 1, 2, 3, 4]
PENALTIES = [0.0, 0.05, 0.10, 0.20]
LIKED = 4.0


def load_ratings():
    rows = []
    with open(os.path.join(DATA_DIR, "ratings.csv"), newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append((int(r["userId"]), int(r["movieId"]), float(r["rating"])))
    return rows


def main():
    movies = load_movies(min_ratings=1)          # the full catalogue the website shows
    idx = {m["id"]: i for i, m in enumerate(movies)}
    G = np.array([[g in m["genres"] for g in GENRES] for m in movies], dtype=float)
    n_genres = G.sum(1)
    title_rank = np.argsort(np.argsort([m["title"] for m in movies]))  # for ties, like picker.py

    by_user = defaultdict(list)
    for u, mid, r in load_ratings():
        if mid in idx:
            by_user[u].append((idx[mid], r))
    users = sorted(u for u in by_user if len(by_user[u]) >= 8)

    names = [f"Picker, penalty {int(p * 100)}%" for p in PENALTIES] + \
            ["Same genres, random order", "Most-rated for everyone"]
    res = {n: {"hit": [], "prec": [], "fit": []} for n in names}

    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        train, test = {}, {}
        for u in users:
            items = by_user[u][:]
            rng.shuffle(items)
            k = max(1, len(items) // 4)
            test[u], train[u] = items[:k], items[k:]

        # averages and counts from the training ratings only
        tot = np.zeros(len(movies)); cnt = np.zeros(len(movies))
        for u in users:
            for i, r in train[u]:
                tot[i] += r; cnt[i] += 1
        avg = np.where(cnt > 0, tot / np.maximum(cnt, 1), 0.0)
        unknown = (cnt < WELL_KNOWN).astype(int)
        popular_order = np.lexsort((title_rank, -cnt))

        stats = {n: [0, 0, 0, 0] for n in names}   # hits-users, hit-items, fit-items, n-users
        for u in users:
            liked_train = [i for i, r in train[u] if r >= LIKED]
            relevant = {i for i, r in test[u] if r >= LIKED}
            if not liked_train or not relevant:
                continue
            c = Counter()
            for i in liked_train:
                for g in np.flatnonzero(G[i]):
                    c[g] += 1
            picks = [g for g, _ in sorted(c.items(), key=lambda x: (-x[1], x[0]))[:3]]
            L = np.zeros(len(GENRES)); L[picks] = 1
            shared = G @ L
            seen = np.zeros(len(movies), bool); seen[[i for i, _ in train[u]]] = True
            ok = (shared > 0) & ~seen

            lists = {}
            for p, name in zip(PENALTIES, names):
                score = np.maximum(0, shared / len(picks) - p * (n_genres - shared))
                order = np.lexsort((title_rank, -cnt, -avg, -score, unknown))
                lists[name] = [i for i in order if ok[i]][:TOP]
            cand = np.flatnonzero(ok)
            lists["Same genres, random order"] = list(rng.choice(cand, min(TOP, len(cand)), replace=False))
            lists["Most-rated for everyone"] = [i for i in popular_order if not seen[i]][:TOP]

            for name, rec in lists.items():
                h = sum(i in relevant for i in rec)
                s = stats[name]
                s[0] += h > 0; s[1] += h; s[2] += sum(shared[i] >= 2 for i in rec); s[3] += 1
        for name, (hu, hi, fi, n) in stats.items():
            res[name]["hit"].append(hu / n)
            res[name]["prec"].append(hi / (n * TOP))
            res[name]["fit"].append(fi / (n * TOP))

    out = {}
    print(f"{'Method':30} {'HitRate@10':>14} {'Precision@10':>15} {'Genre fit':>10}")
    for name in names:
        r = {k: (float(np.mean(v)), float(np.std(v))) for k, v in res[name].items()}
        out[name] = r
        print(f"{name:30} {r['hit'][0]:.3f} ± {r['hit'][1]:.3f}   {r['prec'][0]:.3f} ± {r['prec'][1]:.3f}"
              f"   {r['fit'][0]:.0%}")
    with open("results.json", "w") as f:
        json.dump({"viewers": len(users), "top": TOP, "seeds": SEEDS, "results": out}, f, indent=2)

    # sanity check: the fast version above ranks like picker.recommend()
    liked = ["Action", "Crime", "Drama"]
    L = np.array([g in liked for g in GENRES], float); shared = G @ L
    score = np.maximum(0, shared / 3 - 0.05 * (n_genres - shared))
    c_all = np.array([m["votes"] for m in movies]); a_all = np.array([m["rating"] for m in movies])
    order = np.lexsort((title_rank, -c_all, -a_all, -score, (c_all < WELL_KNOWN).astype(int)))
    fast = [movies[i]["id"] for i in order if shared[i] > 0][:TOP]
    assert fast == [m["id"] for _, m in recommend(movies, liked)], "fast ranking differs"


if __name__ == "__main__":
    main()
