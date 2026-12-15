"""Clinical Evidence Omission Auditor (CEOA) core package."""

import os

# On macOS arm64, preloading lightgbm before torch with OMP_NUM_THREADS=1 prevents
# duplicate libomp.dylib OpenMP deadlocks/segfaults in mixed PyTorch + LightGBM runs.
os.environ.setdefault("OMP_NUM_THREADS", "1")
try:
    import lightgbm as _lgb_preload  # noqa: F401
except Exception:
    pass

__version__ = "0.1.0"
