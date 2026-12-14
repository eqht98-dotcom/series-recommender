# Movie Picker — CSC 387 Project

Pick the genres you like and get **10 movies** to watch, ranked by how well they
match your taste and by real ratings from real people.

**Try it:** https://eqht98-dotcom.github.io/series-recommender/

**Presentation video (about 4 minutes):** https://eqht98-dotcom.github.io/series-recommender/presentation.mp4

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
- Movies that share no genre with you are not shown. Hidden movies are skipped.

## Files
| File | Purpose |
|---|---|
| `picker.py` | The recommender (96 lines): loads the data, computes the match, ranks. Run it for a command-line version. |
| `evaluate.py` | Offline test on 610 real MovieLens viewers. |
| `build_data.py` | Writes `docs/movies.js` (the movie list the website uses) from the dataset. |
| `docs/index.html` | The website (same rules as `picker.py`). |
| `docs/presentation.mp4` | The team's recorded presentation (plays at the link above). |
| `ml-latest-small/` | The MovieLens dataset (see its README for the licence). |

## Run
```bash
python picker.py        # command-line version, no packages needed
python evaluate.py      # offline test (no packages needed, about a minute)
python build_data.py    # only if you change the data
```

## Offline test (610 real viewers, 5 random splits, top 10)
Each viewer's 3 most-liked genres stand in for the genres they would tick; 25 % of their ratings are hidden.
A hit is a hidden movie they rated 4 or more.

| Method | HitRate@10 | Suggestions with ≥ 2 of the 3 genres |
|---|---|---|
| **Movie Picker** | **0.273** | **100 %** |
| Random movies from the same genres | 0.028 | 24 % |
| Most-rated movies for everyone | 0.594 | 22 % |

The ranking finds liked movies about 10 times more often than random movies from the same genres.
Recommending the most-rated movies scores more hits, because people mostly rate popular movies,
but almost 4 in 5 of those suggestions ignore the genres you picked, and everyone gets the same list.

## Data
- **Ratings and genres:** MovieLens `ml-latest-small` — all 9,690 movies in the dataset (every movie at least one person rated), up to 2018.
  Well-known movies (20+ ratings) come first, so one lucky 5-star rating can't push an unknown movie to the top.
- **Director, cast, length, story source:** looked up live from [Wikidata](https://www.wikidata.org)
  by the movie's IMDb id when you open a movie. Wikidata is open and free; some movies have missing fields.
- Hidden movies are saved in your browser only. Another device or clearing the browser brings them back.

## Credit
F. Maxwell Harper and Joseph A. Konstan. 2015. *The MovieLens Datasets: History and Context.*
ACM Transactions on Interactive Intelligent Systems 5(4): 19. https://doi.org/10.1145/2827872
