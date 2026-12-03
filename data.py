"""
data.py
-------
Builds the dataset used by the TV-series recommender.

Why synthetic ratings?
    Real viewing histories are private personal data (see the ethics section of
    the report), so we generate *realistic but fake* viewers instead. Each fake
    viewer has hidden genre tastes; their ratings are produced from those
    tastes plus random noise. Because we know the hidden tastes, we can check
    whether the recommender actually discovers them.

The series and their genres are real; only the viewers and ratings are fake.
Everything is generated from a fixed random seed, so every run gives the
same data and the same results (reproducibility).
"""

import numpy as np

# The genre "tags" that describe every series.
TAGS = ["Drama", "Comedy", "Crime", "Thriller", "Sci-Fi", "Fantasy", "Action", "Romance"]

# 30 series: (code, title, {genre: weight}).
# Weights say how strongly a series belongs to a genre (0..1).
SERIES = [
    ("S01", "Breaking Bad",            {"Crime": 1.0, "Drama": 0.9, "Thriller": 0.6}),
    ("S02", "Better Call Saul",        {"Crime": 0.8, "Drama": 0.9, "Comedy": 0.3}),
    ("S03", "The Sopranos",            {"Crime": 1.0, "Drama": 0.9}),
    ("S04", "Narcos",                  {"Crime": 1.0, "Drama": 0.6, "Action": 0.5}),
    ("S05", "Money Heist",             {"Crime": 0.9, "Thriller": 0.8, "Action": 0.6}),
    ("S06", "Peaky Blinders",          {"Crime": 0.9, "Drama": 0.7, "Action": 0.4}),
    ("S07", "Sherlock",                {"Crime": 0.7, "Thriller": 0.8}),
    ("S08", "True Detective",          {"Crime": 0.9, "Thriller": 0.8, "Drama": 0.5}),
    ("S09", "Mindhunter",              {"Crime": 0.9, "Thriller": 0.7, "Drama": 0.5}),
    ("S10", "Dark",                    {"Sci-Fi": 0.9, "Thriller": 0.8, "Drama": 0.5}),
    ("S11", "Stranger Things",         {"Sci-Fi": 0.8, "Fantasy": 0.5, "Thriller": 0.5}),
    ("S12", "Black Mirror",            {"Sci-Fi": 1.0, "Thriller": 0.6, "Drama": 0.4}),
    ("S13", "Westworld",               {"Sci-Fi": 1.0, "Drama": 0.5, "Action": 0.4}),
    ("S14", "The Expanse",             {"Sci-Fi": 1.0, "Action": 0.6, "Drama": 0.4}),
    ("S15", "Severance",               {"Sci-Fi": 0.8, "Thriller": 0.7, "Comedy": 0.3}),
    ("S16", "Game of Thrones",         {"Fantasy": 1.0, "Drama": 0.7, "Action": 0.7}),
    ("S17", "The Witcher",             {"Fantasy": 1.0, "Action": 0.8}),
    ("S18", "House of the Dragon",     {"Fantasy": 1.0, "Drama": 0.8}),
    ("S19", "Arcane",                  {"Fantasy": 0.8, "Action": 0.7, "Sci-Fi": 0.4}),
    ("S20", "The Mandalorian",         {"Sci-Fi": 0.8, "Action": 0.9}),
    ("S21", "Vikings",                 {"Action": 0.9, "Drama": 0.7}),
    ("S22", "Resurrection: Ertugrul",  {"Action": 0.9, "Drama": 0.8}),
    ("S23", "The Boys",                {"Action": 0.9, "Comedy": 0.5, "Sci-Fi": 0.4}),
    ("S24", "Friends",                 {"Comedy": 1.0, "Romance": 0.6}),
    ("S25", "The Office",              {"Comedy": 1.0}),
    ("S26", "Brooklyn Nine-Nine",      {"Comedy": 1.0, "Crime": 0.4}),
    ("S27", "Tash Ma Tash",            {"Comedy": 1.0, "Drama": 0.3}),
    ("S28", "Crash Landing on You",    {"Romance": 1.0, "Comedy": 0.5, "Drama": 0.5}),
    ("S29", "Bridgerton",              {"Romance": 1.0, "Drama": 0.7}),
    ("S30", "Al Hayba",                {"Drama": 0.8, "Crime": 0.7, "Romance": 0.5, "Action": 0.5}),
]


def series_feature_matrix():
    """Return a (num_series x num_tags) matrix of genre weights."""
    M = np.zeros((len(SERIES), len(TAGS)))
    for i, (_, _, tags) in enumerate(SERIES):
        for tag, w in tags.items():
            M[i, TAGS.index(tag)] = w
    return M


def generate_ratings(num_viewers=200, seed=42):
    """
    Create a (num_viewers x num_series) rating matrix.
    0 means "viewer has not watched / rated this series"; 1..5 are ratings.

    Each viewer:
      * gets 1-2 favourite genres (strong taste) and random weak tastes,
      * has watched 8-14 series,
      * rates each series from taste match + personal bias + noise.

    Returns (ratings, hidden_tastes).
    """
    rng = np.random.default_rng(seed)
    F = series_feature_matrix()
    # Normalise each series' genre vector so long genre lists don't dominate.
    F_norm = F / np.linalg.norm(F, axis=1, keepdims=True)

    n_series, n_tags = F.shape
    R = np.zeros((num_viewers, n_series))
    tastes = np.zeros((num_viewers, n_tags))

    for u in range(num_viewers):
        # Hidden taste profile.
        prefs = rng.uniform(0.0, 0.3, n_tags)              # weak background taste
        favs = rng.choice(n_tags, size=rng.integers(1, 3), replace=False)
        prefs[favs] = rng.uniform(0.8, 1.0, len(favs))       # strong favourite genres
        tastes[u] = prefs

        # Viewers tend to watch series they like, but not always
        # (friends' advice, trending shows...). Sample with a mild bias.
        match = F_norm @ (prefs / np.linalg.norm(prefs))     # 0..1 similarity
        p = 0.4 + match
        p = p / p.sum()
        n_watched = rng.integers(8, 15)
        watched = rng.choice(n_series, size=n_watched, replace=False, p=p)

        bias = rng.normal(0, 0.3)                            # generous vs strict raters
        for s in watched:
            score = 1.0 + 4.0 * match[s] + bias + rng.normal(0, 0.5)
            R[u, s] = int(np.clip(np.round(score), 1, 5))

    return R, tastes


def series_label(i):
    """Human-readable title such as 'Breaking Bad'."""
    return SERIES[i][1]
