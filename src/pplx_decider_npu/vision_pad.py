"""Whole-window copy padding for supported NPU patch counts."""

import numpy as np

SIZES = (1024, 4096, 8192)


def copy_index(n):
    if (
        isinstance(n, bool)
        or not isinstance(n, (int, np.integer))
        or n <= 0
        or n % 4
        or n > SIZES[-1]
    ):
        raise ValueError(f"Unsupported patch count: {n}")
    size = next(s for s in SIZES if s >= n)
    nw = n // 4
    extra = (size - n) // 4
    reps = np.full(nw, extra // nw, np.int64)
    rest = extra % nw
    i = np.arange(nw)
    reps += ((i + 1) * rest // nw > i * rest // nw).astype(np.int64)
    win = np.repeat(np.arange(nw), reps)
    copies = (4 * win[:, None] + np.arange(4)[None, :]).reshape(-1)
    return np.concatenate([np.arange(n, dtype=np.int64), copies.astype(np.int64)])
