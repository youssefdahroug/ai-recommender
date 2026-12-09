"""Full-catalogue ranking metrics: the held-out item is ranked against every movie."""
import numpy as np


def evaluate(scorer, train_u, train_i, test_u, test_i, n_items, k=10, batch=512):
    """scorer(users: np.ndarray) -> (len(users), n_items) float32 scores."""
    hits = 0
    ndcg = 0.0
    mrr = 0.0
    n = len(test_u)
    disc = 1.0 / np.log2(np.arange(2, k + 2))
    for s in range(0, n, batch):
        uu = test_u[s:s + batch]
        S = np.asarray(scorer(uu), dtype=np.float32)
        # remove items the user already rated in training
        mask = np.zeros_like(S, dtype=bool)
        rows = np.repeat(np.arange(len(uu)), np.bincount(uu, minlength=0)[uu])
        # simpler: build per-user seen lists from a dict
        for r, u in enumerate(uu):
            seen = SEEN.get(int(u))
            if seen is not None:
                mask[r, seen] = True
        S[mask] = -np.inf
        top = np.argpartition(-S, k, axis=1)[:, :k]
        rows_idx = np.arange(len(uu))[:, None]
        order = np.argsort(-S[rows_idx, top], axis=1)
        top = top[rows_idx, order]
        for r, u in enumerate(uu):
            t = int(test_i[s + r])
            where = np.where(top[r] == t)[0]
            if len(where):
                hits += 1
                rank = int(where[0])
                ndcg += disc[rank]
                mrr += 1.0 / (rank + 1)
    return {
        "n_users": int(n),
        "k": int(k),
        "hr@k": hits / n,
        "ndcg@k": ndcg / n,
        "mrr@k": mrr / n,
    }


SEEN = {}


def set_seen(train_u, train_i):
    global SEEN
    SEEN = {}
    for u, i in zip(train_u, train_i):
        SEEN.setdefault(int(u), []).append(int(i))
    SEEN = {u: np.array(v, dtype=np.int32) for u, v in SEEN.items()}


def evaluate_sampled(scorer, train_u, train_i, test_u, test_i, n_items, k=10, n_neg=99, seed=0, batch=512):
    """The protocol used in the NCF paper: 1 held-out item + 99 random unseen items."""
    rng = np.random.default_rng(seed)
    hits, ndcg, mrr = 0, 0.0, 0.0
    disc = 1.0 / np.log2(np.arange(2, k + 2))
    n = len(test_u)
    for s in range(0, n, batch):
        uu = test_u[s:s + batch]
        S = np.asarray(scorer(uu), dtype=np.float32)
        for r, u in enumerate(uu):
            t = int(test_i[s + r])
            seen = set(SEEN.get(int(u), []).tolist())
            cand = [t]
            while len(cand) < n_neg + 1:
                j = int(rng.integers(0, n_items))
                if j not in seen and j != t:
                    cand.append(j)
            cand = np.array(cand)
            sc = S[r][cand]
            order = np.argsort(-sc)
            where = np.where(cand[order] == t)[0]
            if len(where) and where[0] < k:
                hits += 1
                ndcg += disc[int(where[0])]
                mrr += 1.0 / (int(where[0]) + 1)
    return {"n_users": int(n), "k": int(k), "negatives": int(n_neg),
            "hr@k": hits / n, "ndcg@k": ndcg / n, "mrr@k": mrr / n}
