"""Set deterministic seeds for Python, NumPy, and MLX when MLX is available."""

import random

import numpy as np


def set_seed(seed: int) -> None:
    """Seed the standard library and NumPy. MLX is seeded only if it imports.

    Example:
        python -c "from utils.seed import set_seed; set_seed(42)"
    """
    random.seed(seed)
    np.random.seed(seed)
    try:
        import mlx.core as mx

        mx.random.seed(seed)
    except Exception:
        # Metal may be unavailable in a sandbox. Data code must still be deterministic.
        return
