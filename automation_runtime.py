"""Read-only execution policy shared by the PMX automation entry points.

An explicit export route belongs to a single invocation, not to the saved
scene preferences. ContextVar also keeps nested/batch invocations isolated.
"""

from contextlib import contextmanager
from contextvars import ContextVar


_EXPORT_ROUTE = ContextVar('gem2_automation_export_route', default='')
EXPORT_ROUTES = frozenset({'GOH', 'MOWAS2', 'CUSTOM'})


def normalize_export_route(route):
    value = str(route or '').strip().upper()
    if value and value not in EXPORT_ROUTES:
        raise ValueError('Unknown GEM2 export route: ' + value)
    return value


def current_export_route():
    return _EXPORT_ROUTE.get()


@contextmanager
def export_route_scope(route):
    """Override effective policy without modifying RNA or user settings."""
    token = _EXPORT_ROUTE.set(normalize_export_route(route))
    try:
        yield current_export_route()
    finally:
        _EXPORT_ROUTE.reset(token)
