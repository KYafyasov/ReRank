from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix


@dataclass
class Interactions:
    matrix: csr_matrix
    user_to_idx: dict[int, int]
    item_to_idx: dict[int, int]
    idx_to_user: np.ndarray
    idx_to_item: np.ndarray


def build_interactions(train: pd.DataFrame) -> Interactions:
    users = train["visitorid"].unique()
    items = train["itemid"].unique()
    user_to_idx = {u: i for i, u in enumerate(users)}
    item_to_idx = {it: i for i, it in enumerate(items)}

    rows = train["visitorid"].map(user_to_idx).to_numpy()
    cols = train["itemid"].map(item_to_idx).to_numpy()
    data = np.ones(len(train), dtype=np.float32)

    matrix = csr_matrix(
        (data, (rows, cols)),
        shape=(len(users), len(items)),
    )
    matrix.sum_duplicates()

    return Interactions(
        matrix=matrix,
        user_to_idx=user_to_idx,
        item_to_idx=item_to_idx,
        idx_to_user=users,
        idx_to_item=items,
    )
