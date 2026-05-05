from pathlib import Path

import numpy as np
import pandas as pd

from rerank.models.itemknn import ItemKNNModel

PROCESSED_DIR = Path(__file__).resolve().parents[3] / "data" / "processed"

N_CANDIDATES = 200


def generate(model: ItemKNNModel, eval_df: pd.DataFrame) -> pd.DataFrame:
    assert model.interactions is not None
    user_to_idx = model.interactions.user_to_idx
    idx_to_item = model.interactions.idx_to_item

    eval_users = eval_df["visitorid"].unique()
    eval_users = np.array([u for u in eval_users if u in user_to_idx])
    user_idxs = np.array([user_to_idx[u] for u in eval_users])

    user_items = model.interactions.matrix[user_idxs]
    ids, scores = model.model.recommend(
        user_idxs,
        user_items,
        N=N_CANDIDATES,
        filter_already_liked_items=True,
    )

    n_users, k = ids.shape
    out = pd.DataFrame({
        "visitorid": np.repeat(eval_users, k),
        "itemid": idx_to_item[ids.ravel()],
        "score": scores.ravel(),
        "rank": np.tile(np.arange(k), n_users),
    })

    truth = eval_df[["visitorid", "itemid"]].drop_duplicates().assign(label=1)
    out = out.merge(truth, on=["visitorid", "itemid"], how="left")
    out["label"] = out["label"].fillna(0).astype(np.int8)

    return out


if __name__ == "__main__":
    train = pd.read_parquet(PROCESSED_DIR / "train.parquet")
    val = pd.read_parquet(PROCESSED_DIR / "val.parquet")
    test = pd.read_parquet(PROCESSED_DIR / "test.parquet")

    model = ItemKNNModel(k_neighbors=50).fit(train)

    for name, df in [("val", val), ("test", test)]:
        cands = generate(model, df)
        path = PROCESSED_DIR / f"candidates_{name}.parquet"
        cands.to_parquet(path, index=False)
        n_users = cands["visitorid"].nunique()
        n_pos = int(cands["label"].sum())
        recall_at_n = (
            cands.groupby("visitorid")["label"].max().mean()
        )
        print(
            f"{name}: rows={len(cands):,}  users={n_users:,}  "
            f"positives={n_pos:,}  hit-rate@{N_CANDIDATES}={recall_at_n:.4f}"
        )
