from pathlib import Path

import pandas as pd

PROCESSED_DIR = Path(__file__).resolve().parents[3] / "data" / "processed"


def build_item_features(train: pd.DataFrame) -> pd.DataFrame:
    train_end = train["timestamp"].max()
    grouped = train.groupby("itemid")
    feats = pd.DataFrame({
        "item_pop": grouped.size(),
        "item_n_users": grouped["visitorid"].nunique(),
        "item_recency_days": (train_end - grouped["timestamp"].max()).dt.total_seconds() / 86400.0,
    }).reset_index()
    return feats


def build_user_features(train: pd.DataFrame) -> pd.DataFrame:
    train_end = train["timestamp"].max()
    grouped = train.groupby("visitorid")
    feats = pd.DataFrame({
        "user_n_events": grouped.size(),
        "user_n_items": grouped["itemid"].nunique(),
        "user_recency_days": (train_end - grouped["timestamp"].max()).dt.total_seconds() / 86400.0,
    }).reset_index()
    return feats


def attach_features(candidates: pd.DataFrame, train: pd.DataFrame) -> pd.DataFrame:
    item_feats = build_item_features(train)
    user_feats = build_user_features(train)
    out = candidates.merge(item_feats, on="itemid", how="left")
    out = out.merge(user_feats, on="visitorid", how="left")
    return out


if __name__ == "__main__":
    train = pd.read_parquet(PROCESSED_DIR / "train.parquet")
    for name in ("val", "test"):
        cands = pd.read_parquet(PROCESSED_DIR / f"candidates_{name}.parquet")
        feats = attach_features(cands, train)
        path = PROCESSED_DIR / f"features_{name}.parquet"
        feats.to_parquet(path, index=False)
        print(f"{name}: rows={len(feats):,}  cols={feats.columns.tolist()}")
        print(feats.head(3))
