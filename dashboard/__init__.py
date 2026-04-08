def _lazy_import():
    try:
        from .app import TriageDashboard
        return TriageDashboard
    except ImportError:
        return None

# Lazy import to avoid dependency issues
TriageDashboard = None

__all__ = [
    "TriageDashboard"
]
