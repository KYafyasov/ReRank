from pathlib import Path

import pandas as pd

from rerank.data.load import load_events

PROCESSED_DIR = Path(__file__).resolve().parents[3] / "data" / "processed"

MIN_INTERACTIONS = 5
VAL_DAYS = 7
TEST_DAYS = 7


def kcore_filter(df: pd.DataFrame, min_interactions: int) -> pd.DataFrame:
    while True:
        n_before = len(df)
        user_counts = df["visitorid"].value_counts()
        item_counts = df["itemid"].value_counts()
        df = df[
            df["visitorid"].isin(user_counts[user_counts >= min_interactions].index)
            & df["itemid"].isin(item_counts[item_counts >= min_interactions].index)
        ]
        if len(df) == n_before:
            return df


def prepare() -> dict[str, pd.DataFrame]:
    df = load_events()
    df = df[["timestamp", "visitorid", "itemid", "event"]].drop_duplicates()
    df = df.sort_values("timestamp").reset_index(drop=True)

    df = kcore_filter(df, MIN_INTERACTIONS)

    t_max = df["timestamp"].max()
    test_start = t_max - pd.Timedelta(days=TEST_DAYS)
    val_start = test_start - pd.Timedelta(days=VAL_DAYS)

    train = df[df["timestamp"] < val_start]
    val = df[(df["timestamp"] >= val_start) & (df["timestamp"] < test_start)]
    test = df[df["timestamp"] >= test_start]

    train_users = set(train["visitorid"].unique())
    train_items = set(train["itemid"].unique())
    val = val[val["visitorid"].isin(train_users) & val["itemid"].isin(train_items)]
    test = test[test["visitorid"].isin(train_users) & test["itemid"].isin(train_items)]

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    train.to_parquet(PROCESSED_DIR / "train.parquet", index=False)
    val.to_parquet(PROCESSED_DIR / "val.parquet", index=False)
    test.to_parquet(PROCESSED_DIR / "test.parquet", index=False)

    return {"train": train, "val": val, "test": test}


if __name__ == "__main__":
    splits = prepare()
    for name, part in splits.items():
        print(
            f"{name:5s}  rows={len(part):>9,}  "
            f"users={part['visitorid'].nunique():>6,}  "
            f"items={part['itemid'].nunique():>6,}  "
            f"period={part['timestamp'].min()} → {part['timestamp'].max()}"
        )
