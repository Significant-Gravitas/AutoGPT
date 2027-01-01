"""Fail a test that makes tiktoken download a vocabulary file.

The first test in a process to count tokens would pay for the download, on
whatever time limit it has. ``backend/conftest.py`` refuses the download
instead, in CI and wherever ``TIKTOKEN_CACHE_DIR`` is set, and fails that test
even when the code under test handles the refusal.
"""

import requests


class TokenizerDownloadGuard:
    """Stands in for ``tiktoken.load.read_file``, which tiktoken calls only
    for a file its folder doesn't have."""

    def __init__(self) -> None:
        self._refused: list[str] = []

    def read_file(self, blobpath: str) -> bytes:
        self._refused.append(blobpath)
        raise requests.ConnectionError(f"Tests don't download {blobpath}")

    def start(self) -> None:
        self._refused.clear()

    def stop(self) -> list[str]:
        """What the test tried to download."""
        refused, self._refused = self._refused, []
        return sorted(set(refused))


def refused_report(nodeid: str, refused: list[str]) -> str:
    return (
        f"{nodeid} made tiktoken download {', '.join(refused)}. The tests read "
        "these files from TIKTOKEN_CACHE_DIR: set it to a folder and fill it "
        "with `poetry run python -m backend.util.tokenizer`. If the encoding is "
        "a new one, add it to ENCODINGS in backend/util/tokenizer.py, so that "
        "the images carry it too."
    )
