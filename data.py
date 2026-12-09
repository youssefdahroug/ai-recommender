"""MovieLens-1M loading and the leave-one-out ranking split used by every model.

Protocol
--------
* Every rating is an implicit interaction, the usual leave-one-out setup for implicit
  ranking. A rating of 4 or 5 counts as a like, and only likes can be the held-out item,
  so the metric always asks "does the model rank a movie the user liked?".
* For every user with at least 3 likes, the last like by timestamp is the test item and
  the second-to-last like is the validation item. Every other rating stays in training.
* Evaluation ranks the held-out item against the full catalogue, not a sampled
  candidate set: the user's training items are removed and the rest are scored.
"""
import numpy as np
import os

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ml-1m")
LIKE = 4


def load_raw():
    rows = []
    with open(os.path.join(DATA_DIR, "ratings.dat"), encoding="latin-1") as f:
        for line in f:
            u, i, r, t = line.rstrip().split("::")
            rows.append((int(u), int(i), int(float(r)), int(t)))
    return np.array(rows, dtype=np.int64)


def build(verbose=True):
    arr = load_raw()
    users = np.unique(arr[:, 0])
    items = np.unique(arr[:, 1])
    umap = {int(u): k for k, u in enumerate(users)}
    imap = {int(i): k for k, i in enumerate(items)}
    U = np.array([umap[int(u)] for u in arr[:, 0]], dtype=np.int32)
    I = np.array([imap[int(i)] for i in arr[:, 1]], dtype=np.int32)
    R = arr[:, 2].astype(np.int8)
    T = arr[:, 3]

    order = np.lexsort((T, U))
    U, I, R = U[order], I[order], R[order]

    train_u, train_i = [], []
    valid = []
    test = []
    skipped = 0
    start = 0
    n = len(U)
    while start < n:
        end = start
        u = U[start]
        while end < n and U[end] == u:
            end += 1
        idx = np.arange(start, end)
        liked = idx[R[idx] >= LIKE]
        if len(liked) < 3:
            skipped += 1
        else:
            t_item = int(I[liked[-1]])
            v_item = int(I[liked[-2]])
            test.append((int(u), t_item))
            valid.append((int(u), v_item))
            held = {t_item, v_item}
            for j in idx:
                if int(I[j]) not in held:
                    train_u.append(int(u))
                    train_i.append(int(I[j]))
        start = end

    train_u = np.array(train_u, dtype=np.int32)
    train_i = np.array(train_i, dtype=np.int32)
    test_u = np.array([p[0] for p in test], dtype=np.int32)
    test_i = np.array([p[1] for p in test], dtype=np.int32)
    valid_u = np.array([p[0] for p in valid], dtype=np.int32)
    valid_i = np.array([p[1] for p in valid], dtype=np.int32)

    meta = {
        "n_users": int(len(users)),
        "n_items": int(len(items)),
        "n_ratings": int(len(arr)),
        "n_likes": int((R >= LIKE).sum()),
        "n_train_interactions": int(len(train_u)),
        "n_eval_users": int(len(test_u)),
        "users_skipped_few_likes": int(skipped),
        "like_threshold": LIKE,
    }
    if verbose:
        print(meta)
    return train_u, train_i, valid_u, valid_i, test_u, test_i, meta


if __name__ == "__main__":
    build()
