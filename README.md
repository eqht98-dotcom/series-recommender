# Movie Picker — CSC 387 Project

Pick the genres you like and get **10 movies** to watch, ranked by how well they
match your taste and by real ratings from real people.

**Try it:** https://eqht98-dotcom.github.io/series-recommender/

## What it does
1. You tap the genres you like (e.g. Crime, Mystery, Action).
2. You get the 10 best-matching movies.
3. Tap **✕** on a movie you've seen or don't want: it never comes back and a new one takes its place.
4. Tap a movie to see its **director, main cast, length** and whether the story is
   **based on real events**, **adapted from a book**, or **made up**.

The site works in Arabic and English. Movie titles and people's names stay in English.

## How it chooses (the AI part)
A simple content-based match:

- **Match** = how many of your genres the movie has ÷ how many genres you picked,
  minus 5 % for every extra genre the movie has that you didn't pick.
  Picking Action + Crime + Drama: The Dark Knight (Action | Crime | Drama) = 100 %,
  Fight Club (Action | Crime | Drama | Thriller) = 95 %.
  The penalty is small so a strong movie with many genres isn't pushed far down.
- Well-known movies (rated by 20+ people) come first, sorted by match; when two tie, the higher-rated one wins. Lesser-known movies follow in the same order.
- Movies with a 0 % match are not shown. Hidden movies are skipped.

## Files
| File | Purpose |
|---|---|
| `picker.py` | The recommender: loads the data, computes the match, ranks. Run it for a command-line version. |
| `evaluate.py` | Offline test on real MovieLens viewers; writes `results.json`. |
| `build_data.py` | Writes `docs/movies.js` (the movie list the website uses) from the dataset. |
| `docs/index.html` | The website (same rules as `picker.py`). |
| `ml-latest-small/` | The MovieLens dataset (see its README for the licence). |

## Run
```bash
python picker.py        # command-line version, no packages needed
python evaluate.py      # offline test (needs numpy, about 30 s)
python build_data.py    # only if you change the data
```

## Offline test (610 real viewers, 5 random splits, top 10)
Each viewer's 3 most-liked genres stand in for the genres they would tick; 25 % of their ratings are hidden.
A hit is a hidden movie they rated 4 or more.

| Method | HitRate@10 | Precision@10 | Suggestions with ≥ 2 of the 3 genres |
|---|---|---|---|
| Movie Picker, 0 % penalty | 0.315 | 0.047 | 100 % |
| **Movie Picker, 5 % penalty (used)** | **0.263** | **0.037** | **100 %** |
| Movie Picker, 10 % / 20 % penalty | 0.262 / 0.266 | 0.037 | 100 % |
| Same genres, random order | 0.029 | 0.003 | 24 % |
| Most-rated movies for everyone | 0.605 | 0.141 | 23 % |

The ranking is about 9 times better than random movies from the same genres. The 5 % penalty costs some
hits because it favours movies with exactly your genres, which tend to be less watched; we keep it because
it ranks exact matches first, which is what users asked for. Recommending the most-rated movies scores
highest on hits, because people mostly rate popular movies, but 3 in 4 of those suggestions ignore the
genres you picked.

## Data
- **Ratings and genres:** MovieLens `ml-latest-small` — all 9,690 movies in the dataset (every movie at least one person rated), up to 2018.
  Well-known movies (20+ ratings) come first, so one lucky 5-star rating can't push an unknown movie to the top.
- **Director, cast, length, story source:** looked up live from [Wikidata](https://www.wikidata.org)
  by the movie's IMDb id when you open a movie. Wikidata is open and free; some movies have missing fields.
- Hidden movies are saved in your browser only. Another device or clearing the browser brings them back.

## Credit
F. Maxwell Harper and Joseph A. Konstan. 2015. *The MovieLens Datasets: History and Context.*
ACM Transactions on Interactive Intelligent Systems 5(4): 19. https://doi.org/10.1145/2827872
