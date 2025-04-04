from collections.abc import Callable

import pandas as pd
from tqdm import tqdm

from rerank.eval.metrics import map_at_k, ndcg_at_k, recall_at_k

PredictFn = Callable[[int, int], list[int]]


def evaluate(
    predict: PredictFn,
    eval_df: pd.DataFrame,
    k: int = 10,
) -> dict[str, float]:
    user_to_actual = eval_df.groupby("visitorid")["itemid"].apply(set).to_dict()

    recalls, ndcgs, maps = [], [], []
    for user, actual in tqdm(user_to_actual.items(), desc=f"eval@{k}"):
        predicted = predict(user, k)
        recalls.append(recall_at_k(predicted, actual, k))
        ndcgs.append(ndcg_at_k(predicted, actual, k))
        maps.append(map_at_k(predicted, actual, k))

    n = len(recalls)
    return {
        f"recall@{k}": sum(recalls) / n,
        f"ndcg@{k}": sum(ndcgs) / n,
        f"map@{k}": sum(maps) / n,
        "n_users": n,
    }
