"""Render the demo card: 1280x860, dark terminal style."""
import json
import numpy as np
import scipy.sparse as sp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

import data

BG = "#0d1117"
PANEL = "#161b22"
FG = "#e6edf3"
DIM = "#8b949e"
GREEN = "#3fb950"
CYAN = "#58a6ff"
YELLOW = "#d29922"
MONO = "DejaVu Sans Mono"


def load_titles():
    titles = {}
    with open(f"{data.DATA_DIR}/movies.dat", encoding="latin-1") as f:
        for line in f:
            mid, title, genres = line.rstrip("\n").split("::")
            titles[int(mid)] = (title, genres)
    return titles


def main():
    res = json.load(open("results.json"))
    tu, ti, vu, vi, su, si, meta = data.build(verbose=False)
    nu, ni = meta["n_users"], meta["n_items"]
    B = np.load("ease_B.npy")
    X = sp.csr_matrix((np.ones(len(tu), dtype=np.float32), (tu, ti)), shape=(nu, ni))
    titles = load_titles()

    # pick a user whose held-out like EASE ranks in the top 10, to show a real hit
    S = np.asarray(X[su] @ B, dtype=np.float32)
    S[np.arange(len(su))[:, None], X[su].indices] = -np.inf
    # mask seen items properly per row
    S = np.asarray(X[su] @ B, dtype=np.float32)
    for r, u in enumerate(su):
        S[r, X[u].indices] = -np.inf
    hit_rank = None
    chosen = None
    for want in (1, 2, 3):
        for r, t in enumerate(si):
            order = np.argsort(-S[r])[:10]
            if t in order and int(np.where(order == t)[0][0]) + 1 == want:
                chosen, hit_rank = r, want
                break
        if chosen is not None:
            break
    u = int(su[chosen]); t = int(si[chosen])
    order = np.argsort(-S[chosen])[:10]

    fig = plt.figure(figsize=(12.8, 8.6), dpi=100)
    fig.patch.set_facecolor(BG)
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

    for (x, y, w, h) in [(0.03, 0.05, 0.545, 0.735), (0.60, 0.05, 0.37, 0.735)]:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.006,rounding_size=0.012",
                                    linewidth=1.0, edgecolor="#30363d", facecolor=PANEL))

    fig.text(0.035, 0.935, "$ python demo.py --dataset ml-1m --k 10", color=GREEN, fontsize=13, family=MONO)
    fig.text(0.035, 0.885, "ai-recommender", color=FG, fontsize=25, family=MONO, weight="bold")
    fig.text(0.035, 0.845, "MovieLens-1M  ·  6,040 users  ·  3,706 movies  ·  1,000,209 ratings", color=DIM, fontsize=11, family=MONO)
    fig.text(0.035, 0.815, "task: rank the whole catalogue, put a movie the user goes on to like in the top 10", color=DIM, fontsize=11, family=MONO)

    # left: metrics
    fig.text(0.05, 0.755, "full-catalogue ranking, 6,035 held-out users", color=CYAN, fontsize=12, family=MONO, weight="bold")
    hdr = f"{'model':<16}{'HR@10':>9}{'NDCG@10':>10}{'MRR@10':>9}{'1+99 HR':>9}"
    fig.text(0.05, 0.712, hdr, color=DIM, fontsize=11.5, family=MONO)
    fig.text(0.05, 0.698, "-" * 54, color="#30363d", fontsize=11.5, family=MONO)
    rows = [("popularity", "popularity", "d"),
            ("item kNN", "item_knn", "d"),
            ("BPR-MF", "bpr_mf", "d"),
            ("EASE^R", "ease_r", "d")]
    y = 0.662
    for label, key, _ in rows:
        m = res["full_catalogue"][key]
        s = res["sampled_1_plus_99"][key]
        color = GREEN if key == "ease_r" else FG
        line = f"{label:<16}{m['hr@10']:>9.4f}{m['ndcg@10']:>10.4f}{m['mrr@10']:>9.4f}{s['hr@10']:>9.3f}"
        fig.text(0.05, y, line, color=color, fontsize=12, family=MONO,
                 weight="bold" if key == "ease_r" else "normal")
        y -= 0.038

    fig.text(0.05, 0.485, "lift over showing the most popular movies:", color=DIM, fontsize=11, family=MONO)
    lift = res["full_catalogue"]["ease_r"]["hr@10"] / res["full_catalogue"]["popularity"]["hr@10"]
    fig.text(0.05, 0.452, f"EASE^R  {lift:.1f}x HR@10   {res['full_catalogue']['ease_r']['ndcg@10'] / res['full_catalogue']['popularity']['ndcg@10']:.1f}x NDCG@10",
             color=YELLOW, fontsize=15, family=MONO, weight="bold")
    fig.text(0.05, 0.408, "cost: one 3,706 x 3,706 matrix inverse", color=DIM, fontsize=11, family=MONO)
    fig.text(0.05, 0.378, "12 seconds on one CPU core, no epochs, no GPU", color=DIM, fontsize=11, family=MONO)
    fig.text(0.05, 0.335, "the 80-epoch neural MF scored lower on both metrics", color=DIM, fontsize=11, family=MONO)

    fig.text(0.05, 0.275, "how it works", color=CYAN, fontsize=12, family=MONO, weight="bold")
    lines = ["B = -P / diag(P),   P = (X'X + 500 I)^-1",
             "X: binary user x movie matrix, diagonal of B zeroed",
             "score = X @ B, then drop what the user already rated"]
    yy = 0.235
    for l in lines:
        fig.text(0.05, yy, l, color=FG, fontsize=11.5, family=MONO)
        yy -= 0.035

    fig.text(0.05, 0.115, "validation picks lambda; the test item is the user's last like by time", color=DIM, fontsize=10.5, family=MONO)
    fig.text(0.05, 0.082, "1+99 column: same model, ranked against 99 random unseen movies", color=DIM, fontsize=10.5, family=MONO)

    # right: recommendations
    fig.text(0.625, 0.755, f"top 10 for user {u + 1}", color=CYAN, fontsize=12, family=MONO, weight="bold")
    yy = 0.715
    for r, i in enumerate(order, 1):
        title, genres = titles.get(int(i) + 1, ("?", "?"))
        title = title if len(title) <= 34 else title[:33] + "…"
        color = GREEN if int(i) == t else FG
        fig.text(0.625, yy, f"{r:2d}. {title}", color=color, fontsize=10.8, family=MONO,
                 weight="bold" if int(i) == t else "normal")
        fig.text(0.945, yy, f"{genres.split('|')[0][:12]}", color=DIM, fontsize=9.5, family=MONO, ha="right")
        yy -= 0.039

    held_title = titles.get(t + 1, ("?", "?"))[0]
    fig.text(0.625, yy - 0.015, f"held-out like found at rank {hit_rank}", color=GREEN, fontsize=11.5, family=MONO, weight="bold")
    fig.text(0.625, yy - 0.05, held_title[:34], color=DIM, fontsize=10.5, family=MONO)

    fig.text(0.035, 0.022, "github.com/youssefdahroug/ai-recommender", color=DIM, fontsize=10.5, family=MONO)
    fig.savefig("demo.png", facecolor=BG)
    print("wrote demo.png", "user", u + 1, "hit_rank", hit_rank)


if __name__ == "__main__":
    main()
