from pathlib import Path

import pandas as pd
from catboost import CatBoostRanker, Pool

from rerank.eval.evaluate import evaluate

PROCESSED_DIR = Path(__file__).resolve().parents[3] / "data" / "processed"

FEATURES = [
    "score",
    "rank",
    "item_pop",
    "item_n_users",
    "item_recency_days",
    "user_n_events",
    "user_n_items",
    "user_recency_days",
]


def make_pool(df: pd.DataFrame) -> Pool:
    df = df.sort_values("visitorid").reset_index(drop=True)
    return Pool(
        data=df[FEATURES],
        label=df["label"],
        group_id=df["visitorid"],
    )


def train_ranker(train_df: pd.DataFrame) -> CatBoostRanker:
    pool = make_pool(train_df)
    model = CatBoostRanker(
        loss_function="YetiRank",
        iterations=500,
        learning_rate=0.05,
        depth=6,
        random_seed=42,
        verbose=50,
    )
    model.fit(pool)
    return model


def rerank(model: CatBoostRanker, test_df: pd.DataFrame) -> dict[int, list[int]]:
    test_df = test_df.copy()
    test_df["pred"] = model.predict(test_df[FEATURES])
    test_df = test_df.sort_values(["visitorid", "pred"], ascending=[True, False])
    return test_df.groupby("visitorid")["itemid"].apply(list).to_dict()


if __name__ == "__main__":
    val_feat = pd.read_parquet(PROCESSED_DIR / "features_val.parquet")
    test_feat = pd.read_parquet(PROCESSED_DIR / "features_test.parquet")
    test = pd.read_parquet(PROCESSED_DIR / "test.parquet")

    model = train_ranker(val_feat)
    user_to_items = rerank(model, test_feat)

    def predict(user: int, k: int) -> list[int]:
        return user_to_items.get(user, [])[:k]

    metrics = evaluate(predict, test, ks=(10, 100, 200))
    print("ranker @ test:")
    for name, value in metrics.items():
        print(f"  {name}: {value:.4f}" if isinstance(value, float) else f"  {name}: {value}")

    print("\nfeature importances:")
    importances = model.get_feature_importance(type="PredictionValuesChange")
    for feat, imp in sorted(zip(FEATURES, importances), key=lambda x: -x[1]):
        print(f"  {feat}: {imp:.2f}")
