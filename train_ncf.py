"""Train the neural collaborative filter with the same BPR pairwise objective."""
import argparse
import json
import os
import time
import numpy as np
import scipy.sparse as sp
import torch

import data
import evaluate
from models import NCF

CKPT = "ncf_ckpt.pt"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--dim", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--reg", type=float, default=1e-5)
    ap.add_argument("--batch", type=int, default=8192)
    args = ap.parse_args()

    tu, ti, vu, vi, su, si, meta = data.build(verbose=False)
    n_users, n_items = meta["n_users"], meta["n_items"]
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    dense = np.zeros((n_users, n_items), dtype=bool)
    dense[tu, ti] = True

    model = NCF(n_users, n_items, args.dim)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    start_ep, best, log = 1, {"hr": -1, "epoch": -1, "state": None}, []
    if os.path.exists(CKPT):
        ck = torch.load(CKPT, weights_only=False)
        model.load_state_dict(ck["state"])
        opt.load_state_dict(ck["opt"])
        start_ep, best, log = ck["epoch"] + 1, ck["best"], ck["log"]
        print("resuming from epoch", start_ep, flush=True)

    def scorer(users):
        with torch.no_grad():
            return model.score(torch.as_tensor(users, dtype=torch.long)).numpy()

    evaluate.set_seen(tu, ti)
    t0 = time.time()
    for ep in range(start_ep, args.epochs + 1):
        perm = rng.permutation(len(tu))
        total, nb = 0.0, 0
        for s in range(0, len(perm), args.batch):
            idx = perm[s:s + args.batch]
            u = torch.as_tensor(tu[idx], dtype=torch.long)
            i = torch.as_tensor(ti[idx], dtype=torch.long)
            j = torch.as_tensor(rng.integers(0, n_items, size=len(idx)), dtype=torch.long)
            bad = dense[tu[idx], j.numpy()]
            tries = 0
            while bad.any() and tries < 5:
                j[torch.as_tensor(bad)] = torch.as_tensor(rng.integers(0, n_items, size=int(bad.sum())), dtype=torch.long)
                bad = dense[tu[idx], j.numpy()]
                tries += 1
            x = model(u, i) - model(u, j)
            loss = -torch.nn.functional.logsigmoid(x).mean()
            loss = loss + args.reg * (model.user(u).pow(2).sum() + model.item(i).pow(2).sum() + model.item(j).pow(2).sum()) / len(idx)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.detach())
            nb += 1
        if ep % 3 == 0 or ep == args.epochs:
            v = evaluate.evaluate(scorer, tu, ti, vu, vi, n_items)
            log.append({"epoch": ep, "loss": total / nb, "valid": v})
            print(ep, round(total / nb, 4), {k: round(float(v[k]), 4) for k in ("hr@k", "ndcg@k", "mrr@k")}, flush=True)
            if v["hr@k"] > best["hr"]:
                best = {"hr": float(v["hr@k"]), "epoch": ep,
                        "state": {k: t.detach().clone() for k, t in model.state_dict().items()}}
            torch.save({"state": model.state_dict(), "opt": opt.state_dict(), "epoch": ep,
                        "best": best, "log": log}, CKPT)

    model.load_state_dict(best["state"])
    torch.save({"state": model.state_dict(), "dim": args.dim, "best_epoch": best["epoch"]}, "ncf.pt")
    test = evaluate.evaluate(scorer, tu, ti, su, si, n_items)
    print("best epoch", best["epoch"], "test", {k: round(float(v), 4) for k, v in test.items() if k in ("hr@k", "ndcg@k", "mrr@k")}, "elapsed", round(time.time() - t0, 1))
    json.dump({"model": "ncf_mlp", "dim": args.dim, "best_epoch": best["epoch"],
               "valid_history": log, "test": test, "meta": meta}, open("results_ncf.json", "w"), indent=1)


if __name__ == "__main__":
    main()
