"""
main.py
-------
Interactive demo of the movie recommender (real MovieLens ratings).

  python main.py            -> menu
  Option 1: existing viewer (enter a MovieLens userId) -> recommendations from BOTH methods
  Option 2: new viewer      (set genre tastes)         -> content-based only (cold start)
"""

import numpy as np

from data import TAGS, load_data, movie_label
from recommender import ContentBasedRecommender, ItemCFRecommender

K = 5


def existing_viewer(data, cb, cf):
    R, ids = data["R"], data["user_ids"]
    uid = int(input(f"Viewer ID ({ids[0]}-{ids[-1]}): "))
    if uid not in ids:
        print("This viewer rated fewer than 10 of our movies, so they are not in the data. Try another ID.")
        return
    u = ids.index(uid)
    rated = np.where(R[u] > 0)[0]
    print(f"\nViewer {uid} has rated {len(rated)} movies. Their favourites:")
    for c in sorted(rated, key=lambda c: -R[u, c])[:8]:
        print(f"   {R[u, c]:.1f}  {movie_label(data, c)}")

    print(f"\nContent-based (matches your favourite genres):")
    for rank, c in enumerate(cb.recommend(u, K), 1):
        genres = ", ".join(TAGS[t] for t in cb.explain(u, c))
        print(f" {rank}. {movie_label(data, c)}" + (f"   [{genres}]" if genres else ""))

    print(f"\nCollaborative filtering (viewers like you also liked):")
    for rank, c in enumerate(cf.recommend(u, K), 1):
        why = ", ".join(movie_label(data, r) for r in cf.explain(u, c))
        print(f" {rank}. {movie_label(data, c)}")
        if why:
            print(f"      because you liked: {why}")


def new_viewer(data, cb):
    print("Rate your interest in each genre from 0 (none) to 5 (love it):")
    profile = np.array([float(input(f"   {t:12s}: ") or 0) for t in TAGS])
    s = cb.scores_from_profile(profile)
    print(f"\nTop {K} recommendations for you (content-based):")
    for rank, c in enumerate(np.argsort(-s, kind="stable")[:K], 1):
        print(f" {rank}. {movie_label(data, c)}   (match {s[c]:.2f})")


def main():
    data = load_data()
    cb = ContentBasedRecommender(data["F"]).fit(data["R"])
    cf = ItemCFRecommender(neighbours=10).fit(data["R"])
    print(f"Movie Recommender  |  {len(data['user_ids'])} real viewers, "
          f"{len(data['movies'])} movies (MovieLens)")
    while True:
        choice = input("\n[1] Existing viewer  [2] New viewer  [q] Quit > ").strip()
        try:
            if choice == "1":
                existing_viewer(data, cb, cf)
            elif choice == "2":
                new_viewer(data, cb)
            elif choice.lower() == "q":
                break
        except (ValueError, IndexError):
            print("Invalid input, try again.")


if __name__ == "__main__":
    main()
