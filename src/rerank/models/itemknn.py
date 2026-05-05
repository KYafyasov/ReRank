from pathlib import Path

import pandas as pd
from implicit.nearest_neighbours import CosineRecommender

from rerank.data.matrix import Interactions, build_interactions
from rerank.eval.evaluate import evaluate

PROCESSED_DIR = Path(__file__).resolve().parents[3] / "data" / "processed"


class ItemKNNModel:
    def __init__(self, k_neighbors: int = 50) -> None:
        self.model = CosineRecommender(K=k_neighbors)
        self.interactions: Interactions | None = None

    def fit(self, train: pd.DataFrame) -> "ItemKNNModel":
        self.interactions = build_interactions(train)
        self.model.fit(self.interactions.matrix, show_progress=True)
        return self

    def recommend(self, user: int, k: int) -> list[int]:
        assert self.interactions is not None
        idx = self.interactions.user_to_idx.get(user)
        if idx is None:
            return []
        ids, _ = self.model.recommend(
            idx,
            self.interactions.matrix[idx],
            N=k,
            filter_already_liked_items=True,
        )
        return [int(self.interactions.idx_to_item[i]) for i in ids]


if __name__ == "__main__":
    train = pd.read_parquet(PROCESSED_DIR / "train.parquet")
    val = pd.read_parquet(PROCESSED_DIR / "val.parquet")

    model = ItemKNNModel(k_neighbors=50).fit(train)
    metrics = evaluate(model.recommend, val, ks=(10, 100, 200))
    print("itemknn @ val:")
    for name, value in metrics.items():
        print(f"  {name}: {value:.4f}" if isinstance(value, float) else f"  {name}: {value}")
