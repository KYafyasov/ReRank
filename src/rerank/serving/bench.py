import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

PROCESSED_DIR = Path(__file__).resolve().parents[3] / "data" / "processed"

URL = "http://localhost:8000/recommend"
N_REQUESTS = 500


def main() -> None:
    test = pd.read_parquet(PROCESSED_DIR / "test.parquet")
    users = test["visitorid"].unique()
    rng = np.random.default_rng(42)
    sample = rng.choice(users, size=N_REQUESTS, replace=True)

    for u in sample[:10]:
        requests.get(f"{URL}/{int(u)}")

    latencies = []
    for u in sample:
        t0 = time.perf_counter()
        r = requests.get(f"{URL}/{int(u)}")
        dt = (time.perf_counter() - t0) * 1000
        if r.status_code == 200:
            latencies.append(dt)

    arr = np.array(latencies)
    print(f"requests: {len(arr)} / {N_REQUESTS}")
    print(f"p50: {np.percentile(arr, 50):.1f} ms")
    print(f"p95: {np.percentile(arr, 95):.1f} ms")
    print(f"p99: {np.percentile(arr, 99):.1f} ms")
    print(f"mean: {arr.mean():.1f} ms")
    print(f"max: {arr.max():.1f} ms")


if __name__ == "__main__":
    main()
