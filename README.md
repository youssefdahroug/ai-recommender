# ai-recommender

Top-10 movie recommendation on MovieLens-1M: a closed-form linear autoencoder (EASE^R)
against a neural matrix factorisation, an item-kNN baseline and "just show the most
popular movies".

The short version: the closed-form model wins, and it trains in about 12 seconds on one
CPU core with no epochs, no GPU and no tuning loop.

![demo](demo.png)

## Results

6,035 users with at least three likes. Every model ranks the **whole catalogue**
(3,706 movies) with the movies the user already rated removed.

| model | HR@10 | NDCG@10 | MRR@10 | HR@10, 1 positive + 99 random negatives |
|---|---|---|---|---|
| popularity | 0.0429 | 0.0208 | 0.0142 | 0.503 |
| item kNN (cosine) | 0.0830 | 0.0432 | 0.0311 | 0.570 |
| BPR-MF, 80 epochs | 0.1024 | 0.0491 | 0.0331 | 0.727 |
| **EASE^R, closed form** | **0.1246** | **0.0621** | **0.0435** | **0.742** |

EASE^R is 2.9x the popularity baseline on HR@10 and 3.0x on NDCG@10. The 80-epoch neural
matrix factorisation scores lower than it on both metrics while costing about 20x the
training time.

The last column is the protocol used in the neural collaborative filtering paper (one
held-out item ranked against 99 random unseen movies). It is easier than ranking 3,706
movies and is included so the numbers can be compared with published work, not because it
is the headline.

## Data and split

* MovieLens-1M: 1,000,209 ratings, 6,040 users, 3,706 movies (`ml-1m/ratings.dat`).
* A rating of 4 or 5 counts as a like. Only likes can be the held-out item, so the metric
  always asks "does the model rank a movie the user liked?".
* Leave-one-out by timestamp, per user: the last like is the test item, the second-to-last
  like is the validation item, every other rating stays in training.
* Evaluation is full-catalogue ranking with the user's training items masked. Nothing is
  sampled away in the headline numbers.

## How EASE^R works

With `X` the binary user x movie matrix and `G = X'X + lambda I`:

```
P = inv(G)
B = -P / diag(P)      # diagonal set to 0
score(u) = X[u] @ B
```

`lambda = 500` was chosen on the validation split from {200, 500, 1000}. The diagonal of
`B` is zeroed so an item the user already rated never scores itself.

## Reproduce

```bash
# 1. data
curl -O https://files.grouplens.org/datasets/movielens/ml-1m.zip && unzip ml-1m.zip

# 2. baselines (popularity, item kNN) -> results_baselines.json
python3 -c "import data, evaluate, baselines, json; \
  tu,ti,vu,vi,su,si,m=data.build(); evaluate.set_seen(tu,ti); \
  print(evaluate.evaluate(baselines.popularity(tu,ti,m['n_items']),tu,ti,su,si,m['n_items']))"

# 3. EASE^R -> ease_B.npy, results_ease.json
python3 -c "import data, evaluate, ease, json, numpy as np; \
  tu,ti,vu,vi,su,si,m=data.build(); evaluate.set_seen(tu,ti); \
  X,B=ease.fit(tu,ti,m['n_users'],m['n_items'],500.0); np.save('ease_B.npy',B); \
  print(evaluate.evaluate(ease.scorer(X,B),tu,ti,su,si,m['n_items']))"

# 4. neural matrix factorisation -> bpr.pt, results_bpr.json (about 3 minutes on one core)
python3 train_bpr.py --epochs 80 --lr 2e-3 --dim 64

# 5. the 1+99 protocol -> results_sampled.json
python3 eval_sampled.py

# 6. recommendations for one user
python3 predict.py --user 43

# 7. the demo image
python3 demo.py
```

Training scripts checkpoint every evaluation and resume from the checkpoint, so they can
be stopped and restarted.

## Files

| file | what it does |
|---|---|
| `data.py` | loads ml-1m, builds the leave-one-out split |
| `evaluate.py` | full-catalogue HR@10 / NDCG@10 / MRR@10, plus the 1+99 variant |
| `baselines.py` | popularity, item-item cosine kNN |
| `ease.py` | EASE^R fit and scorer |
| `models.py` | BPR matrix factorisation, neural collaborative filter |
| `train_bpr.py` | trains BPR-MF with negative sampling |
| `train_ncf.py` | trains the MLP variant (slower, kept for comparison) |
| `eval_sampled.py` | the 1 positive + 99 negatives numbers |
| `predict.py` | top-10 for one user, with titles |
| `demo.py` | renders `demo.png` |
| `results.json` | every number in the table above |

## Limitations

* One held-out item per user makes HR@10 a noisy, pessimistic metric: a single miss counts
  the same as a list of ten misses.
* EASE^R needs one `n_items x n_items` inverse. At 3,706 movies that is fine; at a million
  items it is not, and it would need a low-rank or iterative approximation.
* No content features. A new movie with no ratings cannot be recommended, which is the
  cold-start problem this project does not solve.
* `train_ncf.py` is included but the MLP did not beat matrix factorisation in the epochs it
  was given, so its numbers are not in the table.

## License

MIT
