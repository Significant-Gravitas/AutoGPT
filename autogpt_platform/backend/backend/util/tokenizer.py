"""The vocabulary files tiktoken counts tokens with.

tiktoken doesn't ship them: it downloads an encoding's file the first time a
process uses it, unless the folder in ``TIKTOKEN_CACHE_DIR`` already has it.
The images set that variable and carry the files, which their build fetches with

    TIKTOKEN_CACHE_DIR=<folder> python -m backend.util.tokenizer

so nothing is downloaded while they run. tiktoken checks every file it reads
against the SHA-256 in its own release, which poetry.lock pins.

Where a file is missing after all, as on a development machine, tiktoken still
downloads it, but a server that stops answering no longer holds it forever, and
``load_encoding`` keeps the wait off the event loop.

The image build runs this file without the rest of the backend, so it imports
nothing from there.
"""

import asyncio
import os
import sys
from time import sleep

import requests
import tiktoken
import tiktoken.load
import tiktoken.registry

# Every encoding a model we offer is counted with; tokenizer_test.py compares
# this with the models. o200k_harmony reads o200k_base's file.
ENCODINGS = ("cl100k_base", "o200k_base", "o200k_harmony")

# Seconds to connect, and to wait for the next part of the file.
DOWNLOAD_TIMEOUT = (10.0, 30.0)
_FETCH_ATTEMPTS = 3

_read_file = tiktoken.load.read_file


def read_file(blobpath: str) -> bytes:
    """tiktoken's own reader, which sets no time limit on a download."""
    if not blobpath.startswith(("http://", "https://")):
        return _read_file(blobpath)
    response = requests.get(blobpath, timeout=DOWNLOAD_TIMEOUT)
    response.raise_for_status()
    return response.content


tiktoken.load.read_file = read_file


async def load_encoding(name: str) -> None:
    """Load an encoding this process hasn't used yet on a worker thread, in
    case its file has to be downloaded first."""
    if name not in tiktoken.registry.ENCODINGS:
        await asyncio.to_thread(tiktoken.get_encoding, name)


def main() -> None:
    folder = os.environ.get("TIKTOKEN_CACHE_DIR")
    if not folder:
        sys.exit("Set TIKTOKEN_CACHE_DIR to the folder the files go in.")
    for name in ENCODINGS:
        _fetch(name)
    print(f"{folder} has the files for {', '.join(ENCODINGS)}")


def _fetch(name: str) -> None:
    for attempt in range(1, _FETCH_ATTEMPTS + 1):
        try:
            tiktoken.get_encoding(name)
            return
        except requests.RequestException as error:
            if attempt == _FETCH_ATTEMPTS:
                raise
            print(f"{name}: attempt {attempt} failed, trying again: {error}")
            sleep(attempt)


if __name__ == "__main__":
    main()
