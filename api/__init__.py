def _lazy_import():
    try:
        from .server import app, TriageAPIServer
        return app, TriageAPIServer
    except ImportError:
        return None, None

# Lazy imports to avoid dependency issues
app, TriageAPIServer = None, None

__all__ = [
    "app",
    "TriageAPIServer"
]
