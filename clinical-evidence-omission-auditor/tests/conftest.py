"""Pytest session hooks for CEOA.

Preloads LightGBM before PyTorch on macOS arm64 with OMP_NUM_THREADS=1 to avoid
duplicate libomp conflicts when running mixed LightGBM + PyTorch test suites.
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
try:
    import lightgbm  # noqa: F401
except Exception:
    pass
