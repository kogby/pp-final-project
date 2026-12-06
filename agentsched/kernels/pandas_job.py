"""A pandas script typical of agent data tasks: build, join, group, sort.

    python pandas_job.py <million rows> [passes]

Builds the tables once, then runs the join/group/sort pipeline <passes> times.
The work is fixed, so under contention the run takes longer.
"""

import sys
import time

import numpy as np
import pandas as pd

n = int(float(sys.argv[1]) * 1_000_000) if len(sys.argv) > 1 else 5_000_000
passes = int(sys.argv[2]) if len(sys.argv) > 2 else 1
t0 = time.perf_counter()
rng = np.random.default_rng(0)
df = pd.DataFrame({
    "user": rng.integers(0, n // 50, n),
    "item": rng.integers(0, 10_000, n),
    "price": rng.random(n) * 100,
    "qty": rng.integers(1, 10, n),
})
items = pd.DataFrame({"item": np.arange(10_000), "cat": rng.integers(0, 50, 10_000)})
t1 = time.perf_counter()
top = 0.0
for _ in range(passes):
    m = df.merge(items, on="item")
    m["rev"] = m.price * m.qty
    by_user = m.groupby("user").agg(rev=("rev", "sum"), n=("qty", "size"))
    by_cat = m.groupby("cat").rev.describe()
    top = by_user.sort_values("rev", ascending=False).rev.iloc[0]
t2 = time.perf_counter()
print(f"rows={n} passes={passes} top={top:.1f} build={t1 - t0:.2f}s "
      f"pass={(t2 - t1) / max(passes, 1):.2f}s")
