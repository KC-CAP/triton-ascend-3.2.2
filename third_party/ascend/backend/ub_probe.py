"""Collect UB evidence from one real compiler invocation in a tuning group."""

from contextlib import contextmanager
from contextvars import ContextVar

_active_probe = ContextVar("ascend_ub_probe", default=None)


def active_ub_probe():
    return _active_probe.get()


@contextmanager
def capture_ub_probe():
    evidence = {}
    token = _active_probe.set(evidence)
    try:
        yield evidence
    finally:
        _active_probe.reset(token)
