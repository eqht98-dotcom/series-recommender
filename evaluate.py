"""
evaluate.py
-----------
Offline evaluation: Content-based vs Item-based collaborative filtering.

Method (hold-out test):
  * For every viewer, hide 25% of their ratings (the "test set").
  * Train each model on the remaining 75%.
  * Ask for the top-5 recommendations and check them against the hidden ratings.
  * A hidden series counts as "relevant" if the viewer rated it 4 or 5.
  * Repeat with 5 different random splits and report mean +/- std.

Metrics:
  Precision@5  - of the 5 series recommended, what fraction were relevant?
  Recall@5     - of the viewer's relevant hidden series, what fraction did we find?
  HitRate@5    - fraction of viewers who got at least one relevant series.
  TrueMatch@5  - average similarity between recommended series and the viewer's
                 *hidden* taste profile (possible only because the data is synthetic).
  Coverage     - fraction of the 30 series that get recommended to anyone.

Run:  python evaluate.py
"""

import json
import numpy as np

from data import generate_ratings, series_feature_matrix
from recommender import ContentBasedRecommender, ItemCFRecommender

K = 5
TEST_FRACTION = 0.25
SEEDS = [1, 2, 3, 4, 5]


def train_test_split(R, rng):
    """Hide TEST_FRACTION of each viewer's ratings. Returns (train, test)."""
    train, test = R.copy(), np.zeros_like(R)
    for u in range(R.shape[0]):
        rated = np.where(R[u] > 0)[0]
        n_test = max(1, int(round(TEST_FRACTION * len(rated))))
        hide = rng.choice(rated, size=n_test, replace=False)
        test[u, hide] = R[u, hide]
        train[u, hide] = 0
    return train, test


def evaluate_model(model, train, test, tastes, F):
    model.fit(train)
    Fn = F / np.linalg.norm(F, axis=1, keepdims=True)
    P, Rc, H, TM, recommended = [], [], [], [], set()

    for u in range(train.shape[0]):
        relevant = set(np.where(test[u] >= 4)[0])
        recs = model.recommend(u, K)
        recommended.update(recs)

        # True taste match (ground truth known only for synthetic data).
        prof = tastes[u] / np.linalg.norm(tastes[u])
        TM.append(float(np.mean(Fn[recs] @ prof)))

        if not relevant:          # nothing to find for this viewer; skip P/R
            continue
        hits = len(relevant.intersection(recs))
        P.append(hits / K)
        Rc.append(hits / len(relevant))
        H.append(1.0 if hits else 0.0)

    return {"precision": np.mean(P), "recall": np.mean(Rc), "hit_rate": np.mean(H),
            "true_match": np.mean(TM), "coverage": len(recommended) / train.shape[1]}


def best_possible_precision(test):
    """Highest P@5 any model could reach: limited by how many relevant series are hidden."""
    rel = (test >= 4).sum(axis=1)
    rel = rel[rel > 0]
    return float(np.mean(np.minimum(rel, K) / K))


def run():
    R, tastes = generate_ratings()
    F = series_feature_matrix()
    print(f"Dataset: {R.shape[0]} viewers, {R.shape[1]} series, "
          f"{int((R > 0).sum())} ratings, sparsity {1 - (R > 0).mean():.1%}")

    models = {
        "Content-based": lambda: ContentBasedRecommender(F),
        "Item-CF": lambda: ItemCFRecommender(neighbours=10),
    }

    results, ceilings = {}, []
    for seed in SEEDS:
        tr, te = train_test_split(R, np.random.default_rng(seed))
        ceilings.append(best_possible_precision(te))
        for name, make in models.items():
            m = evaluate_model(make(), tr, te, tastes, F)
            for key, val in m.items():
                results.setdefault(name, {}).setdefault(key, []).append(val)

    summary = {name: {k: (float(np.mean(v)), float(np.std(v))) for k, v in ms.items()}
               for name, ms in results.items()}
    ceiling = float(np.mean(ceilings))

    print(f"\nResults over {len(SEEDS)} splits (mean +/- std), K={K}:")
    header = f"{'Model':16s}{'P@5':>14s}{'R@5':>14s}{'Hit@5':>14s}{'TrueMatch':>14s}{'Coverage':>10s}"
    print(header)
    print("-" * len(header))
    for name, s in summary.items():
        row = f"{name:16s}"
        for key in ["precision", "recall", "hit_rate", "true_match"]:
            mu, sd = s[key]
            row += f"{mu:>8.3f}±{sd:.3f}"
        row += f"{s['coverage'][0]:>10.0%}"
        print(row)
    print(f"\nBest possible Precision@5 on these test sets: {ceiling:.3f}")

    with open("results.json", "w") as f:
        json.dump({"dataset": {"viewers": int(R.shape[0]), "series": int(R.shape[1]),
                               "ratings": int((R > 0).sum()),
                               "sparsity": float(1 - (R > 0).mean())},
                   "best_possible_precision": ceiling,
                   "summary": summary}, f, indent=2)

    try:
        make_chart(summary)
    except ImportError:
        print("(matplotlib not installed - chart skipped)")
    return summary


def make_chart(summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = list(summary)
    metrics = [("precision", "Precision@5"), ("recall", "Recall@5"), ("hit_rate", "HitRate@5")]
    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(len(metrics))
    for i, name in enumerate(names):
        ax.bar(x + (i - 0.5) * 0.36, [summary[name][k][0] for k, _ in metrics], 0.36,
               yerr=[summary[name][k][1] for k, _ in metrics], label=name, capsize=3)
    ax.set_xticks(x)
    ax.set_xticklabels([label for _, label in metrics])
    ax.set_ylim(0, 1)
    ax.set_title("Content-based vs Item-CF (5 splits, mean ± std)")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig("chart_models.png", dpi=160)
    print("Chart saved: chart_models.png")


if __name__ == "__main__":
    run()
