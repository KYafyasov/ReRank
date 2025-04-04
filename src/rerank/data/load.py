from pathlib import Path

import pandas as pd

RAW_DIR = Path(__file__).resolve().parents[3] / "data" / "raw"
EVENTS_PATH = RAW_DIR / "events.csv"


def load_events() -> pd.DataFrame:
    if not EVENTS_PATH.exists():
        raise FileNotFoundError(
            f"{EVENTS_PATH} not found. Download from "
            "https://www.kaggle.com/datasets/retailrocket/ecommerce-dataset "
            "and place events.csv in data/raw/."
        )
    df = pd.read_csv(EVENTS_PATH)
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
    return df


if __name__ == "__main__":
    df = load_events()
    print(f"rows: {len(df):,}")
    print(f"users: {df['visitorid'].nunique():,}")
    print(f"items: {df['itemid'].nunique():,}")
    print(f"period: {df['timestamp'].min()} → {df['timestamp'].max()}")
    print("\nevent counts:")
    print(df["event"].value_counts())
    print("\nhead:")
    print(df.head())
