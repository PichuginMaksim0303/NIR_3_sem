"""Simple profiling helpers.

Provides a context manager to measure the wall‑clock time of a block
and accumulate profiling statistics.  This is useful to identify
bottlenecks during optimisation and tuning.
"""

from __future__ import annotations

import time
from contextlib import contextmanager
from typing import Dict, Generator


@contextmanager
def timing(section: str, timings: Dict[str, float]) -> Generator[None, None, None]:
    """Context manager to time a named code section.

    Parameters
    ----------
    section:
        Name of the section being timed (used as key in ``timings``).
    timings:
        Dictionary mapping section names to accumulated time.  The
        elapsed time for this section will be added to ``timings[section]``.
    """
    t0 = time.perf_counter()
    yield
    dt = time.perf_counter() - t0
    timings[section] = timings.get(section, 0.0) + dt