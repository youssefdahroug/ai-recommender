"""Two non-personalised / neighbourhood baselines that a recommender has to beat."""
import numpy as np
from scipy import sparse


def popularity(train_u, train_i, n_items):
    counts = np.bincount(train_i, minlength=n_items).astype(np.float32)
    counts = counts / (counts.max() + 1e-9)
    return lambda users: np.tile(counts, (len(users), 1))


def item_knn(train_u, train_i, n_users, n_items):
    X = sparse.csr_matrix(
        (np.ones(len(train_u), dtype=np.float32), (train_u, train_i)),
        shape=(n_users, n_items),
    )
    norms = np.sqrt(np.asarray(X.multiply(X).sum(axis=0)).ravel()) + 1e-9
    Xn = X.multiply(1.0 / norms).tocsr()
    S = (Xn.T @ Xn).toarray().astype(np.float32)
    np.fill_diagonal(S, 0.0)

    def scorer(users):
        return np.asarray(X[users] @ S, dtype=np.float32)

    return scorer, X
