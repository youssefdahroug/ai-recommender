"""EASE^R: a closed-form linear autoencoder for top-N recommendation (Steck 2019).

B = -P / diag(P) with P = (X^T X + lambda I)^-1 and the diagonal of B zeroed, so the
model never scores an item it was trained on. No gradients, no epochs: one matrix inverse.
"""
import numpy as np
import scipy.sparse as sp


def fit(train_u, train_i, n_users, n_items, lam=500.0):
    X = sp.csr_matrix((np.ones(len(train_u), dtype=np.float32), (train_u, train_i)),
                      shape=(n_users, n_items))
    G = (X.T @ X).toarray().astype(np.float64)
    G[np.diag_indices(n_items)] += lam
    P = np.linalg.inv(G)
    B = -P / np.diag(P)[None, :]
    np.fill_diagonal(B, 0.0)
    B = B.astype(np.float32)
    return X, B


def scorer(X, B):
    return lambda users: np.asarray(X[users] @ B, dtype=np.float32)
