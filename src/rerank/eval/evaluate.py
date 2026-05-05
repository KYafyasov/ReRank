from collections.abc import Callable

import pandas as pd
from tqdm import tqdm

from rerank.eval.metrics import map_at_k, ndcg_at_k, recall_at_k

PredictFn = Callable[[int, int], list[int]]


def evaluate(
    predict: PredictFn,
    eval_df: pd.DataFrame,
    ks: tuple[int, ...] = (10, 100),
) -> dict[str, float]:
    user_to_actual = eval_df.groupby("visitorid")["itemid"].apply(set).to_dict()
    max_k = max(ks)

    sums: dict[str, float] = {}
    for k in ks:
        sums[f"recall@{k}"] = 0.0
        sums[f"ndcg@{k}"] = 0.0
        sums[f"map@{k}"] = 0.0

    for user, actual in tqdm(user_to_actual.items(), desc=f"eval@{max_k}"):
        predicted = predict(user, max_k)
        for k in ks:
            sums[f"recall@{k}"] += recall_at_k(predicted, actual, k)
            sums[f"ndcg@{k}"] += ndcg_at_k(predicted, actual, k)
            sums[f"map@{k}"] += map_at_k(predicted, actual, k)

    n = len(user_to_actual)
    out = {name: total / n for name, total in sums.items()}
    out["n_users"] = n
    return out
