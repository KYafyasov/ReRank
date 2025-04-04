import numpy as np


def recall_at_k(predicted: list[int], actual: set[int], k: int) -> float:
    if not actual:
        return 0.0
    top_k = predicted[:k]
    hits = sum(1 for item in top_k if item in actual)
    return hits / len(actual)


def ndcg_at_k(predicted: list[int], actual: set[int], k: int) -> float:
    if not actual:
        return 0.0
    top_k = predicted[:k]
    dcg = sum(1.0 / np.log2(i + 2) for i, item in enumerate(top_k) if item in actual)
    ideal_hits = min(len(actual), k)
    idcg = sum(1.0 / np.log2(i + 2) for i in range(ideal_hits))
    return dcg / idcg if idcg > 0 else 0.0


def map_at_k(predicted: list[int], actual: set[int], k: int) -> float:
    if not actual:
        return 0.0
    top_k = predicted[:k]
    hits = 0
    score = 0.0
    for i, item in enumerate(top_k):
        if item in actual:
            hits += 1
            score += hits / (i + 1)
    return score / min(len(actual), k)
