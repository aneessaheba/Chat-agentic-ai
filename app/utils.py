from typing import Iterable

import numpy as np


def cosine_similarity(a: Iterable[float], b: Iterable[float]) -> float:
    va = np.fromiter((float(x) for x in a), dtype=float)
    vb = np.fromiter((float(x) for x in b), dtype=float)
    if va.size == 0 or vb.size == 0:
        return 0.0

    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
    if denom == 0.0:
        return 0.0

    return float(np.dot(va, vb) / denom)
