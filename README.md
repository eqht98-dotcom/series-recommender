# TV Series Recommender — CSC 387 Project

A small AI system that recommends TV series to viewers, comparing two classic methods:
content-based filtering and item-based collaborative filtering.

## Files
| File | Purpose |
|---|---|
| `data.py` | 30 real series with genre weights + synthetic ratings for 200 viewers (fixed seed) |
| `recommender.py` | Content-based and Item-based CF recommenders |
| `evaluate.py` | Hold-out evaluation (Precision/Recall/HitRate@5, coverage), chart |
| `main.py` | Interactive demo (existing viewer: both methods; new viewer: content-based) |

## Run
```bash
pip install numpy matplotlib     # matplotlib only needed for the chart
python evaluate.py               # prints results, writes results.json + chart
python main.py                   # interactive demo
```

## Results (5 random splits, mean ± std)
| Model | P@5 | R@5 | Hit@5 | Coverage |
|---|---|---|---|---|
| Content-based | 0.196 ± 0.012 | 0.698 ± 0.040 | 0.776 ± 0.040 | 100% |
| Item-CF | 0.169 ± 0.007 | 0.614 ± 0.019 | 0.703 ± 0.015 | 100% |

The highest possible P@5 on these test sets is 0.284 (viewers have only ~1.4 relevant hidden series on average).

## Web demo
`docs/index.html` runs the same two recommenders in the browser, in English or Arabic (no install needed): open it and pick a viewer, or set your own genre tastes.
