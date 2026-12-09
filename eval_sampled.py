"""Secondary metric: the 1-positive + 99-random-negative protocol used in the NCF paper."""
import json
import numpy as np
import scipy.sparse as sp
import torch

import data
import evaluate
import baselines
import ease
from models import BPRMF

tu, ti, vu, vi, su, si, meta = data.build(verbose=False)
nu, ni = meta["n_users"], meta["n_items"]
evaluate.set_seen(tu, ti)

ck = torch.load("bpr.pt", weights_only=False)
m = BPRMF(nu, ni, ck["dim"])
m.load_state_dict(ck["state"])
m.eval()


def bpr_scorer(users):
    with torch.no_grad():
        return m.score(torch.as_tensor(users, dtype=torch.long)).numpy()


B = np.load("ease_B.npy")
X = sp.csr_matrix((np.ones(len(tu), dtype=np.float32), (tu, ti)), shape=(nu, ni))
scorers = {
    "popularity": baselines.popularity(tu, ti, ni),
    "item_knn": baselines.item_knn(tu, ti, nu, ni)[0],
    "bpr_mf": bpr_scorer,
    "ease_r": ease.scorer(X, B),
}
out = {}
for name, sc in scorers.items():
    r = evaluate.evaluate_sampled(sc, tu, ti, su, si, ni)
    out[name] = r
    print(name, {k: round(float(v), 4) for k, v in r.items() if k in ("hr@k", "ndcg@k", "mrr@k")}, flush=True)
json.dump(out, open("results_sampled.json", "w"), indent=1)
