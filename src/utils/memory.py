"""Host and, when available, MLX memory snapshots."""

import psutil


def host_memory() -> dict:
    """Return RAM figures in bytes and a human-readable GiB summary.

    Example:
        python -c "from utils.memory import host_memory; print(host_memory())"
    """
    vm = psutil.virtual_memory()
    return {
        "total_bytes": int(vm.total),
        "available_bytes": int(vm.available),
        "used_bytes": int(vm.used),
        "percent_used": float(vm.percent),
        "total_gib": round(vm.total / (1024**3), 2),
        "available_gib": round(vm.available / (1024**3), 2),
    }


def mlx_peak_gb() -> float | None:
    """Return MLX peak memory in GiB, or None when Metal is unavailable."""
    try:
        import mlx.core as mx

        return round(mx.get_peak_memory() / 1e9, 3)
    except Exception:
        return None
