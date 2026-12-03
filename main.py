"""
main.py
-------
Interactive demo of the series recommender.

  python main.py            -> menu
  Option 1: existing viewer (enter an ID 0-199) -> recommendations from BOTH methods
  Option 2: new viewer      (set genre tastes)  -> content-based only (cold start)
"""

import numpy as np

from data import TAGS, generate_ratings, series_feature_matrix, series_label
from recommender import ContentBasedRecommender, ItemCFRecommender

K = 5


def existing_viewer(cb, cf, R):
    u = int(input(f"Viewer ID (0-{R.shape[0] - 1}): "))
    watched = np.where(R[u] > 0)[0]
    print(f"\nViewer {u} has rated {len(watched)} series:")
    for c in sorted(watched, key=lambda c: -R[u, c]):
        print(f"   {'*' * int(R[u, c]):5s}  {series_label(c)}")

    print(f"\nContent-based (matches your favourite genres):")
    for rank, c in enumerate(cb.recommend(u, K), 1):
        genres = ", ".join(TAGS[t] for t in cb.explain(u, c))
        print(f" {rank}. {series_label(c)}" + (f"   [{genres}]" if genres else ""))

    print(f"\nCollaborative filtering (viewers like you also liked):")
    for rank, c in enumerate(cf.recommend(u, K), 1):
        why = ", ".join(series_label(r) for r in cf.explain(u, c))
        print(f" {rank}. {series_label(c)}")
        if why:
            print(f"      because you liked: {why}")


def new_viewer(cb):
    print("Rate your interest in each genre from 0 (none) to 5 (love it):")
    profile = np.array([float(input(f"   {t:9s}: ") or 0) for t in TAGS])
    s = cb.scores_from_profile(profile)
    print(f"\nTop {K} recommendations for you (content-based):")
    for rank, c in enumerate(np.argsort(-s)[:K], 1):
        print(f" {rank}. {series_label(c)}   (match {s[c]:.2f})")


def main():
    R, _ = generate_ratings()
    F = series_feature_matrix()
    cb = ContentBasedRecommender(F).fit(R)
    cf = ItemCFRecommender(neighbours=10).fit(R)
    print(f"Series Recommender  |  {R.shape[0]} viewers, {R.shape[1]} series")
    while True:
        choice = input("\n[1] Existing viewer  [2] New viewer  [q] Quit > ").strip()
        try:
            if choice == "1":
                existing_viewer(cb, cf, R)
            elif choice == "2":
                new_viewer(cb)
            elif choice.lower() == "q":
                break
        except (ValueError, IndexError):
            print("Invalid input, try again.")


if __name__ == "__main__":
    main()
