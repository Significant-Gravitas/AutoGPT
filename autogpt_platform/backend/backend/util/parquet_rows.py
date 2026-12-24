"""Parquet files read into rows in a short-lived child process.

Each read runs in a fresh interpreter started with ``python -m`` (never a fork of
the calling process) that refuses a file of more than ``MAX_PARQUET_CELLS`` cells
or values, caps its data segment at ``PARQUET_READ_MEMORY_BYTES`` past what its
imports and the file hold, and is killed after ``PARQUET_READ_TIMEOUT_SECONDS``.
It answers with an exit code and at most ``MAX_PARQUET_JSON_BYTES`` of rows as
JSON, never a pickle, and receives only the environment variables in
``CHILD_ENV_ALLOWLIST``. At most ``MAX_PARQUET_READERS`` of those children run
at once per process.
"""

import datetime
import decimal
import io
import json
import logging
import os
import subprocess
import sys
import threading
from typing import Any

if sys.platform != "win32":
    import resource

logger = logging.getLogger(__name__)

MAX_PARQUET_CELLS = 1_000_000
PARQUET_READ_MEMORY_BYTES = 512 * 1024 * 1024
PARQUET_READ_TIMEOUT_SECONDS = 30
MAX_PARQUET_JSON_BYTES = 16 * 1024 * 1024
MAX_PARQUET_READERS = 4  # Reader children at once, each holding its own memory
PARQUET_READER_WAIT_SECONDS = 30  # How long a read waits for a reader before refusal

# What the interpreter needs to start and find the backend package.
CHILD_ENV_ALLOWLIST = (
    "PATH",
    "PYTHONPATH",
    "HOME",
    "LANG",
    "LC_ALL",
    "LC_CTYPE",
    "TMPDIR",
    "SYSTEMROOT",
)

_CHILD_MODULE = "backend.util.parquet_rows"
_EXIT_OK = 0
_EXIT_TOO_LARGE = 3
_EXIT_UNREADABLE = 4
_MAX_ERROR_CHARS = 500
_ARROW_THREADS = 2

# Held from the moment a child starts, so a burst of reads cannot hold more than
# MAX_PARQUET_READERS children's memory at once. A waiter blocks its own thread.
_reader_slots = threading.BoundedSemaphore(MAX_PARQUET_READERS)


def read_parquet_rows(content: bytes) -> list[list[Any]]:
    """The file's rows after a header row of its column names. Missing values
    are None and dates are ISO 8601 strings.

    Raises ``ValueError`` for a file that is not Parquet, is over the limits,
    takes too long to read, or waits too long for one of the
    ``MAX_PARQUET_READERS`` readers.
    """
    if not _reader_slots.acquire(timeout=PARQUET_READER_WAIT_SECONDS):
        logger.error(
            "Parquet reader limit hit",
            extra={
                "json_fields": {
                    "limit": "parquet_readers",
                    "cap": MAX_PARQUET_READERS,
                    "waited_seconds": PARQUET_READER_WAIT_SECONDS,
                }
            },
        )
        raise ValueError(
            f"Too many Parquet files are being read at once: waited "
            f"{PARQUET_READER_WAIT_SECONDS}s for a free reader. Try again."
        )
    try:
        done = subprocess.run(
            [sys.executable, "-m", _CHILD_MODULE],
            input=content,
            capture_output=True,
            timeout=PARQUET_READ_TIMEOUT_SECONDS,
            env=_child_env(),
            check=False,
        )
    except subprocess.TimeoutExpired as e:
        raise ValueError(
            f"Parquet file took longer than {PARQUET_READ_TIMEOUT_SECONDS}s to read"
        ) from e
    finally:
        _reader_slots.release()
    if done.returncode == _EXIT_OK:
        # A missing float, and an infinity, arrive as NaN or Infinity.
        table = json.loads(done.stdout, parse_constant=lambda _: None)
        return [table["columns"], *table["data"]]
    if done.returncode == _EXIT_TOO_LARGE:
        raise ValueError(
            f"Parquet file is too large to read: over {MAX_PARQUET_CELLS:,} values, "
            f"or over {PARQUET_READ_MEMORY_BYTES // 2**20} MiB once read"
        )
    if done.returncode == _EXIT_UNREADABLE:
        reason = done.stderr.decode("utf-8", "replace")[:_MAX_ERROR_CHARS]
        raise ValueError(reason or "Not a readable Parquet file")
    raise ValueError("Parquet file could not be read")


def _child_env() -> dict[str, str]:
    return {
        name: os.environ[name] for name in CHILD_ENV_ALLOWLIST if name in os.environ
    }


# ---------------------------------------------------------------------------
# Child process
# ---------------------------------------------------------------------------


def _child_main() -> int:
    # Heavy, and needed only here: the calling process never imports them.
    import pandas as pd
    import pyarrow.parquet as pq

    content = sys.stdin.buffer.read()
    _limit_memory(_data_in_use())
    try:
        metadata = pq.ParquetFile(io.BytesIO(content)).metadata
        groups = [metadata.row_group(i) for i in range(metadata.num_row_groups)]
        rows = max(metadata.num_rows, sum(group.num_rows for group in groups))
        # A list cell holds many values, so count those as well as the cells.
        values = sum(
            group.column(c).num_values
            for group in groups
            for c in range(group.num_columns)
        )
        if max(rows * metadata.num_columns, values) > MAX_PARQUET_CELLS:
            return _EXIT_TOO_LARGE
        # json writes floats exactly and raises MemoryError at the cap.
        output = json.dumps(
            pd.read_parquet(io.BytesIO(content)).to_dict(orient="split", index=False),
            default=_json_value,
        ).encode()
    except MemoryError:
        return _EXIT_TOO_LARGE
    except Exception as e:
        sys.stderr.write(str(e)[:_MAX_ERROR_CHARS])
        return _EXIT_UNREADABLE
    if len(output) > MAX_PARQUET_JSON_BYTES:
        return _EXIT_TOO_LARGE
    sys.stdout.buffer.write(output)
    sys.stdout.buffer.flush()
    return _EXIT_OK


def _limit_memory(in_use: int) -> None:
    # Set only where it is enforced and VmData can be read.
    if sys.platform != "linux":
        return
    import pyarrow as pa

    # Each Arrow worker's 8 MiB stack counts against the cap, and Arrow's pools
    # otherwise take a worker per core of the host.
    pa.set_cpu_count(_ARROW_THREADS)
    pa.set_io_thread_count(_ARROW_THREADS)
    _, hard = resource.getrlimit(resource.RLIMIT_DATA)
    limit = in_use + PARQUET_READ_MEMORY_BYTES
    if hard != resource.RLIM_INFINITY:
        limit = min(limit, hard)
    resource.setrlimit(resource.RLIMIT_DATA, (limit, hard))


def _data_in_use() -> int:
    """Bytes of this process's data segment, which RLIMIT_DATA bounds."""
    if sys.platform != "linux":
        return 0
    with open("/proc/self/status") as status:
        return next(
            int(line.split()[1]) * 1024 for line in status if line.startswith("VmData:")
        )


def _json_value(value: Any) -> Any:
    """A cell value json cannot write (a list, decimal, date, time, duration, missing
    value or bytes), in the form backend.util.json gives it; anything else as text."""
    import numpy as np
    import pandas as pd

    if isinstance(value, np.ndarray):
        # tolist() would turn nanosecond datetimes into integers.
        return pd.Series(value).tolist() if value.dtype.kind in "mM" else value.tolist()
    if isinstance(value, bytes):
        return value.decode("utf-8", "replace")
    if pd.isna(value):
        return None
    if isinstance(value, decimal.Decimal):
        exponent = value.as_tuple().exponent
        if isinstance(exponent, int) and exponent >= 0:
            return int(value)
        return float(value)
    if isinstance(value, datetime.timedelta):
        return value.total_seconds()
    if isinstance(value, (datetime.date, datetime.time)):
        return value.isoformat()
    return str(value)


if __name__ == "__main__":
    code = _child_main()
    # os._exit skips interpreter cleanup, which would otherwise flush these.
    sys.stdout.flush()
    sys.stderr.flush()
    # Skip teardown: pyarrow's thread pool can wait forever at exit on a worker
    # that needs the GIL to release the read's buffer.
    os._exit(code)
