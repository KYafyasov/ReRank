from pathlib import Path

import pandas as pd

from rerank.eval.evaluate import evaluate
from rerank.models.als import ALSModel
from rerank.models.itemknn import ItemKNNModel
from rerank.models.popularity import PopularityModel

PROCESSED_DIR = Path(__file__).resolve().parents[3] / "data" / "processed"


def main() -> None:
    train = pd.read_parquet(PROCESSED_DIR / "train.parquet")
    test = pd.read_parquet(PROCESSED_DIR / "test.parquet")

    models = {
        "popularity": PopularityModel().fit(train),
        "itemknn": ItemKNNModel(k_neighbors=50).fit(train),
        "als": ALSModel(factors=64, iterations=20, alpha=40.0).fit(train),
    }

    print(f"\n{'model':<12} {'R@10':>8} {'R@100':>8} {'R@200':>8} {'NDCG@10':>8} {'MAP@10':>8}")
    for name, model in models.items():
        m = evaluate(model.recommend, test, ks=(10, 100, 200))
        print(
            f"{name:<12} "
            f"{m['recall@10']:>8.4f} {m['recall@100']:>8.4f} {m['recall@200']:>8.4f} "
            f"{m['ndcg@10']:>8.4f} {m['map@10']:>8.4f}"
        )


if __name__ == "__main__":
    main()
