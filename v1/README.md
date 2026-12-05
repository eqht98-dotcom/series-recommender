# Movie Recommender — CSC 387 Project

> **Earlier version.** Run these files from inside this `v1/` folder. Its web demo is now at `docs/v1/index.html`.

A small AI system that recommends movies using **real ratings from real people**
(the MovieLens dataset), comparing two classic methods:
content-based filtering and item-based collaborative filtering.

## Files
| File | Purpose |
|---|---|
| `data.py` | Loads MovieLens; keeps movies with ≥ 50 ratings and viewers with ≥ 10 of them |
| `recommender.py` | Content-based and Item-based CF recommenders |
| `evaluate.py` | Hold-out evaluation (Precision/Recall/HitRate@5, coverage), chart |
| `main.py` | Interactive demo (existing viewer: both methods; new viewer: content-based) |
| `docs/index.html` | Web demo, English or Arabic, no install needed |
| `ml-latest-small/` | The MovieLens dataset (see its README for the licence) |

## Run
```bash
pip install numpy matplotlib     # matplotlib only needed for the chart
python evaluate.py               # prints results, writes results.json + chart
python main.py                   # interactive demo
```

## Data
562 real viewers, 450 movies, 41,084 ratings (0.5–5 stars); 84% of the viewer–movie grid is empty.
Viewer IDs are the original MovieLens userIds.

## Results (5 random splits, mean ± std)
| Model | P@5 | R@5 | Hit@5 | Coverage |
|---|---|---|---|---|
| Content-based | 0.068 ± 0.003 | 0.031 ± 0.003 | 0.250 ± 0.016 | 83% |
| Item-CF | 0.083 ± 0.004 | 0.032 ± 0.002 | 0.281 ± 0.011 | 92% |

## Dataset credit
This project uses the MovieLens ml-latest-small dataset from GroupLens Research,
University of Minnesota, under its licence (research and education only, no commercial use;
no endorsement by the University of Minnesota or GroupLens is implied).

F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History and Context.
ACM Transactions on Interactive Intelligent Systems (TiiS) 5, 4: 19:1–19:19.
https://doi.org/10.1145/2827872
