"""Print the top-10 recommendations for one MovieLens user from the EASE^R model."""
import argparse
import numpy as np
import scipy.sparse as sp

import data


def load_titles():
    titles = {}
    with open(f"{data.DATA_DIR}/movies.dat", encoding="latin-1") as f:
        for line in f:
            mid, title, genres = line.rstrip("\n").split("::")
            titles[int(mid)] = (title, genres)
    return titles


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", type=int, default=None, help="raw MovieLens user id (1-6040)")
    ap.add_argument("--n", type=int, default=10)
    args = ap.parse_args()
    tu, ti, vu, vi, su, si, meta = data.build(verbose=False)
    nu, ni = meta["n_users"], meta["n_items"]
    B = np.load("ease_B.npy")
    X = sp.csr_matrix((np.ones(len(tu), dtype=np.float32), (tu, ti)), shape=(nu, ni))
    titles = load_titles()

    # raw ids are 1..6040 and our internal index is raw-1 for this dataset
    u = (args.user - 1) if args.user else int(su[0])
    scores = np.asarray(X[u] @ B).ravel()
    scores[X[u].indices] = -np.inf
    top = np.argsort(-scores)[:args.n]
    print(f"user {u + 1}: top {args.n} of {ni} movies")
    for r, i in enumerate(top, 1):
        t, g = titles.get(i + 1, ("?", "?"))
        print(f"{r:2d}. {t[:60]:62s} {g[:28]}")
    held = {int(a): int(b) for a, b in zip(su, si)}
    if u in held:
        t, _ = titles.get(held[u] + 1, ("?", "?"))
        rank = int(np.where(top == held[u])[0][0]) + 1 if held[u] in top else None
        print(f"held-out like: {t} -> " + (f"rank {rank}" if rank else "not in the top 10"))


if __name__ == "__main__":
    main()
