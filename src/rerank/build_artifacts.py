import pickle
from pathlib import Path

import pandas as pd

from rerank.data.features import build_item_features, build_user_features
from rerank.models.itemknn import ItemKNNModel
from rerank.models.ranker import train_ranker

ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = ROOT / "data" / "processed"
ARTIFACTS_DIR = ROOT / "artifacts"


def main() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    train = pd.read_parquet(PROCESSED_DIR / "train.parquet")
    val_feat = pd.read_parquet(PROCESSED_DIR / "features_val.parquet")

    print("fitting ItemKNN...")
    knn = ItemKNNModel(k_neighbors=50).fit(train)
    with (ARTIFACTS_DIR / "itemknn.pkl").open("wb") as f:
        pickle.dump(knn, f)

    print("training ranker...")
    ranker = train_ranker(val_feat)
    ranker.save_model(str(ARTIFACTS_DIR / "ranker.cbm"))

    print("computing feature tables...")
    item_feats = build_item_features(train)
    user_feats = build_user_features(train)
    item_feats.to_parquet(ARTIFACTS_DIR / "item_features.parquet", index=False)
    user_feats.to_parquet(ARTIFACTS_DIR / "user_features.parquet", index=False)

    print(f"saved to {ARTIFACTS_DIR}")


if __name__ == "__main__":
    main()
