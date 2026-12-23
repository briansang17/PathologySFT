"""Set deterministic seeds for Python, NumPy, and MLX when MLX is already loaded."""

import random
import sys

import numpy as np


def set_seed(seed: int) -> None:
    """Seed the standard library and NumPy. MLX is seeded only if already imported.

    Avoiding eager `import mlx.core` prevents Metal initialization SIGABRT in
    CPU-only or sandboxed environments during data/evaluation/test execution.

    Example:
        python -c "from utils.seed import set_seed; set_seed(42)"
    """
    random.seed(seed)
    np.random.seed(seed)
    mx = sys.modules.get("mlx.core")
    if mx is not None:
        try:
            mx.random.seed(seed)
        except Exception:
            return
