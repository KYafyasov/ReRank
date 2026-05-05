import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRanker
from fastapi import FastAPI, HTTPException

from rerank.models.itemknn import ItemKNNModel
from rerank.models.ranker import FEATURES

ARTIFACTS_DIR = Path(__file__).resolve().parents[3] / "artifacts"

CANDIDATES_K = 200

app = FastAPI(title="ReRank")

knn: ItemKNNModel
ranker: CatBoostRanker
item_feats: pd.DataFrame
user_feats: pd.DataFrame


@app.on_event("startup")
def load() -> None:
    global knn, ranker, item_feats, user_feats
    with (ARTIFACTS_DIR / "itemknn.pkl").open("rb") as f:
        knn = pickle.load(f)
    ranker = CatBoostRanker()
    ranker.load_model(str(ARTIFACTS_DIR / "ranker.cbm"))
    item_feats = pd.read_parquet(ARTIFACTS_DIR / "item_features.parquet").set_index("itemid")
    user_feats = pd.read_parquet(ARTIFACTS_DIR / "user_features.parquet").set_index("visitorid")


@app.get("/recommend/{user_id}")
def recommend(user_id: int, k: int = 10) -> dict:
    if user_id not in knn.interactions.user_to_idx:
        raise HTTPException(404, "unknown user")

    idx = knn.interactions.user_to_idx[user_id]
    ids, scores = knn.model.recommend(
        idx,
        knn.interactions.matrix[idx],
        N=CANDIDATES_K,
        filter_already_liked_items=True,
    )
    items = knn.interactions.idx_to_item[ids]

    df = pd.DataFrame({
        "score": scores,
        "rank": np.arange(len(items)),
    }, index=items)

    df = df.join(item_feats, how="left")
    user_row = user_feats.loc[user_id]
    for col, val in user_row.items():
        df[col] = val
    df = df[FEATURES]

    df["pred"] = ranker.predict(df)
    top = df.sort_values("pred", ascending=False).head(k).index.tolist()
    return {"user_id": user_id, "items": [int(x) for x in top]}


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}
