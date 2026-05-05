from pathlib import Path

import pandas as pd
from implicit.als import AlternatingLeastSquares

from rerank.data.matrix import Interactions, build_interactions
from rerank.eval.evaluate import evaluate

PROCESSED_DIR = Path(__file__).resolve().parents[3] / "data" / "processed"


class ALSModel:
    def __init__(
        self,
        factors: int = 64,
        regularization: float = 0.05,
        iterations: int = 20,
        alpha: float = 40.0,
    ) -> None:
        self.alpha = alpha
        self.model = AlternatingLeastSquares(
            factors=factors,
            regularization=regularization,
            iterations=iterations,
            use_gpu=False,
        )
        self.interactions: Interactions | None = None

    def fit(self, train: pd.DataFrame) -> "ALSModel":
        self.interactions = build_interactions(train)
        self.model.fit(self.interactions.matrix * self.alpha, show_progress=True)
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

    model = ALSModel(factors=64, iterations=20, alpha=40.0).fit(train)
    metrics = evaluate(model.recommend, val, ks=(10, 100, 200))
    print("als @ val:")
    for name, value in metrics.items():
        print(f"  {name}: {value:.4f}" if isinstance(value, float) else f"  {name}: {value}")
