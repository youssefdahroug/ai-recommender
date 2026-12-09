"""Two learned rankers: BPR matrix factorisation and a neural collaborative filter."""
import torch
import torch.nn as nn


class BPRMF(nn.Module):
    """Bayesian personalised ranking: matrix factorisation trained on (user, liked, disliked) triples."""

    def __init__(self, n_users, n_items, dim=64):
        super().__init__()
        self.user = nn.Embedding(n_users, dim)
        self.item = nn.Embedding(n_items, dim)
        nn.init.normal_(self.user.weight, std=0.05)
        nn.init.normal_(self.item.weight, std=0.05)

    def score(self, users):
        return self.user(users) @ self.item.weight.T


class NCF(nn.Module):
    """Neural collaborative filtering: user and item embeddings concatenated into an MLP."""

    def __init__(self, n_users, n_items, dim=32, hidden=(128, 64)):
        super().__init__()
        self.user = nn.Embedding(n_users, dim)
        self.item = nn.Embedding(n_items, dim)
        nn.init.normal_(self.user.weight, std=0.05)
        nn.init.normal_(self.item.weight, std=0.05)
        layers = []
        prev = 2 * dim
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.ReLU()]
            prev = h
        layers += [nn.Linear(prev, 1)]
        self.mlp = nn.Sequential(*layers)

    def forward(self, users, items):
        x = torch.cat([self.user(users), self.item(items)], dim=-1)
        return self.mlp(x).squeeze(-1)

    def score(self, users):
        n_items = self.item.num_embeddings
        u = self.user(users)
        out = []
        for s in range(0, n_items, 1024):
            items = torch.arange(s, min(s + 1024, n_items))
            x = torch.cat([u.unsqueeze(1).expand(-1, len(items), -1), self.item(items).unsqueeze(0).expand(len(users), -1, -1)], dim=-1)
            out.append(self.mlp(x).squeeze(-1))
        return torch.cat(out, dim=1)
