from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from rerank.data.matrix import Interactions, build_interactions
from rerank.eval.evaluate import evaluate

PROCESSED_DIR = Path(__file__).resolve().parents[3] / "data" / "processed"


class PairDataset(Dataset):
    def __init__(self, interactions: Interactions) -> None:
        coo = interactions.matrix.tocoo()
        self.users = coo.row.astype(np.int64)
        self.items = coo.col.astype(np.int64)

    def __len__(self) -> int:
        return len(self.users)

    def __getitem__(self, idx: int) -> tuple[int, int]:
        return int(self.users[idx]), int(self.items[idx])


class TwoTower(nn.Module):
    def __init__(self, n_users: int, n_items: int, dim: int = 64) -> None:
        super().__init__()
        self.user_emb = nn.Embedding(n_users, dim)
        self.item_emb = nn.Embedding(n_items, dim)
        nn.init.normal_(self.user_emb.weight, std=0.01)
        nn.init.normal_(self.item_emb.weight, std=0.01)


class TwoTowerModel:
    def __init__(
        self,
        dim: int = 64,
        epochs: int = 15,
        batch_size: int = 512,
        lr: float = 0.005,
        weight_decay: float = 1e-6,
    ) -> None:
        self.dim = dim
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.weight_decay = weight_decay
        self.net: TwoTower | None = None
        self.interactions: Interactions | None = None

    def fit(self, train: pd.DataFrame) -> "TwoTowerModel":
        self.interactions = build_interactions(train)
        n_users, n_items = self.interactions.matrix.shape
        self.net = TwoTower(n_users, n_items, self.dim)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr, weight_decay=self.weight_decay)

        dataset = PairDataset(self.interactions)
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True, drop_last=True)

        self.net.train()
        for epoch in range(self.epochs):
            losses = []
            for u, i in tqdm(loader, desc=f"epoch {epoch+1}/{self.epochs}"):
                u_vec = self.net.user_emb(u)
                i_vec = self.net.item_emb(i)
                logits = u_vec @ i_vec.T
                labels = torch.arange(u.size(0))
                loss = F.cross_entropy(logits, labels)
                opt.zero_grad()
                loss.backward()
                opt.step()
                losses.append(loss.item())
            print(f"  loss: {np.mean(losses):.4f}")
        return self

    @torch.no_grad()
    def recommend(self, user: int, k: int) -> list[int]:
        assert self.net is not None and self.interactions is not None
        idx = self.interactions.user_to_idx.get(user)
        if idx is None:
            return []
        self.net.eval()
        user_vec = self.net.user_emb(torch.tensor([idx]))
        item_mat = self.net.item_emb.weight
        scores = (item_mat @ user_vec.T).squeeze(-1).cpu().numpy()
        seen = set(self.interactions.matrix[idx].indices)
        scores[list(seen)] = -np.inf
        top = np.argpartition(-scores, k)[:k]
        top = top[np.argsort(-scores[top])]
        return [int(self.interactions.idx_to_item[i]) for i in top]


if __name__ == "__main__":
    train = pd.read_parquet(PROCESSED_DIR / "train.parquet")
    val = pd.read_parquet(PROCESSED_DIR / "val.parquet")

    torch.manual_seed(42)
    np.random.seed(42)

    model = TwoTowerModel(dim=64, epochs=15, batch_size=512, lr=0.005).fit(train)
    metrics = evaluate(model.recommend, val, ks=(10, 100, 200))
    print("two-tower @ val:")
    for name, value in metrics.items():
        print(f"  {name}: {value:.4f}" if isinstance(value, float) else f"  {name}: {value}")
