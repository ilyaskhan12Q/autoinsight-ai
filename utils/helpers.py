"""
AutoInsight AI — Helper utilities
"""
from __future__ import annotations
import time
from functools import wraps
from typing import Any, Callable


def timer(label: str = ""):
    """Decorator that prints execution time."""
    def decorator(fn: Callable) -> Callable:
        @wraps(fn)
        def wrapper(*args, **kwargs) -> Any:
            t0 = time.time()
            result = fn(*args, **kwargs)
            elapsed = time.time() - t0
            print(f"[{label or fn.__name__}] completed in {elapsed:.2f}s")
            return result
        return wrapper
    return decorator


def safe_divide(a: float, b: float, default: float = 0.0) -> float:
    return a / b if b != 0 else default


def truncate_list(lst: list, max_items: int = 10) -> list:
    return lst[:max_items] if len(lst) > max_items else lst


def format_metric(value: float, decimals: int = 4) -> str:
    return f"{value:.{decimals}f}"
