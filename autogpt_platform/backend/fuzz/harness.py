"""What the harnesses share: importing their targets, decoding inputs, and
running under libFuzzer.

A harness instruments its targets for coverage only when it runs as the
fuzzer, as ``__main__``. ``corpus_test.py`` imports the same module without
Atheris, which CI doesn't install, to replay its seeds and regressions. The
network tripwire is on whenever target code runs.
"""

import logging
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from importlib import import_module

from fuzz.network import offline


@contextmanager
def target_imports(harness: str, *packages: str) -> Iterator[None]:
    """Import a harness's targets with the network off. When ``harness``, the
    harness module's ``__name__``, is ``__main__``, ``packages`` and their
    submodules are instrumented as they are imported."""
    with offline():
        if harness == "__main__":
            atheris = import_module("atheris")
            with atheris.instrument_imports(include=list(packages)):
                yield
        else:
            yield


def fuzz(test_one_input: Callable[[bytes], None]) -> None:
    """Run ``test_one_input`` under libFuzzer, with the network off. Logging is
    off too: targets log the inputs they refuse, which would slow the fuzzer
    and bury its own output."""
    atheris = import_module("atheris")
    logging.disable(logging.CRITICAL)
    with offline():
        atheris.Setup(sys.argv, atheris.instrument_func(test_one_input))
        atheris.Fuzz()


def text(data: bytes, *, surrogates: bool = False) -> str:
    """``data`` as UTF-8, invalid bytes replaced. With ``surrogates``, bytes
    that encode lone surrogates keep them, as text read from JSON or a file
    name can."""
    if surrogates:
        try:
            return data.decode("utf-8", "surrogatepass")
        except UnicodeDecodeError:
            pass
    return data.decode("utf-8", "replace")
