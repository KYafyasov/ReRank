from pathlib import Path

import pandas as pd

from rerank.eval.evaluate import evaluate

PROCESSED_DIR = Path(__file__).resolve().parents[3] / "data" / "processed"


class PopularityModel:
    def __init__(self) -> None:
        self.ranked_items: list[int] = []
        self.user_seen: dict[int, set[int]] = {}

    def fit(self, train: pd.DataFrame) -> "PopularityModel":
        self.ranked_items = (
            train["itemid"].value_counts().index.tolist()
        )
        self.user_seen = train.groupby("visitorid")["itemid"].apply(set).to_dict()
        return self

    def recommend(self, user: int, k: int) -> list[int]:
        seen = self.user_seen.get(user, set())
        out: list[int] = []
        for item in self.ranked_items:
            if item not in seen:
                out.append(item)
                if len(out) == k:
                    break
        return out


if __name__ == "__main__":
    train = pd.read_parquet(PROCESSED_DIR / "train.parquet")
    val = pd.read_parquet(PROCESSED_DIR / "val.parquet")

    model = PopularityModel().fit(train)
    metrics = evaluate(model.recommend, val, ks=(10, 100, 200))
    print("popularity @ val:")
    for name, value in metrics.items():
        print(f"  {name}: {value:.4f}" if isinstance(value, float) else f"  {name}: {value}")
