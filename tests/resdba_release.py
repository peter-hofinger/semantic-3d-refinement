"""Import from EB-ResDBA's release, though E102's clone is another package `resdba`."""

import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest

RELEASE = Path("data/third_party/resdba_release").resolve()


def forget() -> None:
    """Free the name `resdba` for the next import."""
    for name in [n for n in sys.modules if n.split(".")[0] == "resdba"]:
        del sys.modules[name]


@contextmanager
def released() -> Iterator[None]:
    """Let `resdba` mean the release inside, and nothing yet after; skip without it."""
    if not RELEASE.is_dir():
        pytest.skip(f"clone ResDBA into {RELEASE} (README)", allow_module_level=True)
    path = list(sys.path)
    forget()
    sys.path.insert(0, str(RELEASE))
    try:
        yield
    finally:
        sys.path[:] = path
        forget()
