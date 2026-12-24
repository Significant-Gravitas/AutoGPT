import io
import json
import logging
import subprocess
import sys
import threading
from datetime import date, datetime, time
from decimal import Decimal
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from backend.util import json as backend_json
from backend.util import parquet_rows
from backend.util.parquet_rows import (
    MAX_PARQUET_CELLS,
    MAX_PARQUET_READERS,
    read_parquet_rows,
)


def test_a_table_comes_back_as_rows_with_iso_dates():
    rows = read_parquet_rows(
        _parquet(
            pd.DataFrame(
                {
                    "name": ["Ada", None],
                    "score": [1.23e-14, float("nan")],
                    "seen": [
                        datetime(2026, 1, 2, 3, 4, 5, 123456),
                        datetime(2026, 1, 3),
                    ],
                    "tags": [["a", "b"], []],
                    "price": [Decimal("1.10"), None],
                    "took": [pd.Timedelta(seconds=1.5), None],
                }
            )
        )
    )

    assert rows == [
        ["name", "score", "seen", "tags", "price", "took"],
        ["Ada", 1.23e-14, "2026-01-02T03:04:05.123456", ["a", "b"], 1.1, 1.5],
        [None, None, "2026-01-03T00:00:00", [], None, None],
    ]


def test_a_table_over_the_cell_limit_is_refused():
    with pytest.raises(ValueError, match="too large"):
        read_parquet_rows(_parquet(pd.DataFrame({"a": [0] * (MAX_PARQUET_CELLS + 1)})))


def test_an_unreadable_file_is_refused_with_the_readers_reason():
    with pytest.raises(ValueError, match="magic bytes"):
        read_parquet_rows(b"not parquet at all")


def test_a_read_past_its_time_limit_is_refused(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(parquet_rows, "PARQUET_READ_TIMEOUT_SECONDS", 0.001)

    with pytest.raises(ValueError, match="longer than"):
        read_parquet_rows(_parquet(pd.DataFrame({"a": [1]})))


def test_the_child_gets_only_the_allowed_environment(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("DATABASE_URL", "postgresql://example")
    seen: dict = {}
    real_run = subprocess.run

    def run(*args, **kwargs):
        seen.update(kwargs["env"])
        return real_run(*args, **kwargs)

    monkeypatch.setattr(parquet_rows.subprocess, "run", run)

    read_parquet_rows(_parquet(pd.DataFrame({"a": [1]})))

    assert "DATABASE_URL" not in seen
    assert set(seen) <= set(parquet_rows.CHILD_ENV_ALLOWLIST)


def test_no_more_readers_run_at_once_than_the_cap(monkeypatch: pytest.MonkeyPatch):
    inside = 0
    counted = threading.Lock()
    at_cap = threading.Event()
    over_cap = threading.Event()
    finish = threading.Event()

    def run(*args, **kwargs):
        nonlocal inside
        with counted:
            inside += 1
            if inside >= MAX_PARQUET_READERS:
                at_cap.set()
            if inside > MAX_PARQUET_READERS:
                over_cap.set()
        # Every started reader is held here, so `inside` is the number running.
        finish.wait(timeout=30)
        with counted:
            inside -= 1
        return SimpleNamespace(
            returncode=parquet_rows._EXIT_OK,
            stdout=b'{"columns": [], "data": []}',
            stderr=b"",
        )

    monkeypatch.setattr(parquet_rows.subprocess, "run", run)
    content = _parquet(pd.DataFrame({"a": [1]}))
    start = threading.Barrier(MAX_PARQUET_READERS * 2, timeout=30)
    done: list[object] = []

    def read():
        start.wait()
        # Collected: a thread that drops what it raises reads as a pass.
        try:
            done.append(read_parquet_rows(content))
        except Exception as e:
            done.append(e)

    assert (
        _free_slots(parquet_rows._reader_slots) == MAX_PARQUET_READERS
    ), "a test before this one left a reader held"
    readers = [
        threading.Thread(target=read, daemon=True)
        for _ in range(MAX_PARQUET_READERS * 2)
    ]
    for reader in readers:
        reader.start()
    try:
        assert at_cap.wait(timeout=30), "the readers never ran side by side"
        assert not over_cap.wait(
            timeout=1
        ), f"more than {MAX_PARQUET_READERS} readers ran at once"
    finally:
        finish.set()
        for reader in readers:
            reader.join(timeout=30)

    # Those past the cap waited for a reader and then read, rather than being refused.
    assert done == [[[]]] * (MAX_PARQUET_READERS * 2), done
    assert _free_slots(parquet_rows._reader_slots) == MAX_PARQUET_READERS


def test_a_read_that_waits_too_long_for_a_reader_is_refused(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    monkeypatch.setattr(parquet_rows, "PARQUET_READER_WAIT_SECONDS", 0.01)
    # Readers of its own, drained: monkeypatch puts the shared ones back after.
    taken = threading.BoundedSemaphore(MAX_PARQUET_READERS)
    monkeypatch.setattr(parquet_rows, "_reader_slots", taken)
    for _ in range(MAX_PARQUET_READERS):
        assert taken.acquire()

    with pytest.raises(ValueError, match="being read at once"):
        read_parquet_rows(b"")

    # Logged at ERROR, so Sentry gets an event for every refusal.
    assert [
        (r.levelno, r.getMessage(), r.json_fields)
        for r in caplog.records
        if r.name == parquet_rows.__name__
    ] == [
        (
            logging.ERROR,
            "Parquet reader limit hit",
            {
                "limit": "parquet_readers",
                "cap": MAX_PARQUET_READERS,
                "waited_seconds": 0.01,
            },
        )
    ]


def test_a_read_that_fails_gives_its_reader_back(monkeypatch: pytest.MonkeyPatch):
    def run(*args, **kwargs):
        raise subprocess.TimeoutExpired(cmd="python", timeout=0.001)

    monkeypatch.setattr(parquet_rows.subprocess, "run", run)
    slots = threading.BoundedSemaphore(MAX_PARQUET_READERS)
    monkeypatch.setattr(parquet_rows, "_reader_slots", slots)

    with pytest.raises(ValueError, match="longer than"):
        read_parquet_rows(b"")

    assert _free_slots(slots) == MAX_PARQUET_READERS


def _free_slots(slots: threading.BoundedSemaphore) -> int:
    """Readers nobody holds, counted without keeping any. More than the cap means
    one was released twice."""
    held = [n for n in range(MAX_PARQUET_READERS * 2) if slots.acquire(timeout=0.05)]
    for _ in held:
        slots.release()
    return len(held)


@pytest.mark.skipif(sys.platform != "linux", reason="the cap is set only on Linux")
def test_the_memory_cap_holds_in_a_fresh_process():
    allocate = (
        "from backend.util import parquet_rows as p\n"
        "p._limit_memory(p._data_in_use())\n"
        "bytearray(p.PARQUET_READ_MEMORY_BYTES + 64 * 2**20)\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", allocate], capture_output=True, timeout=60
    )

    assert done.returncode != 0
    assert b"MemoryError" in done.stderr


@pytest.mark.parametrize(
    "case, code",
    [
        ("table", parquet_rows._EXIT_OK),
        ("over the cell limit", parquet_rows._EXIT_TOO_LARGE),
        ("one list cell over the limit", parquet_rows._EXIT_TOO_LARGE),
        ("not parquet", parquet_rows._EXIT_UNREADABLE),
    ],
)
def test_the_child_answers_with_its_exit_code(
    monkeypatch: pytest.MonkeyPatch, case: str, code: int
):
    content = {
        "table": lambda: _parquet(pd.DataFrame({"a": [1, 2]})),
        "over the cell limit": lambda: _parquet(
            pd.DataFrame({"a": [0] * (MAX_PARQUET_CELLS + 1)})
        ),
        "one list cell over the limit": lambda: _list_cell(MAX_PARQUET_CELLS + 1),
        "not parquet": lambda: b"not parquet",
    }[case]()
    limits, stdout = _child_in_process(monkeypatch, content)

    assert parquet_rows._child_main() == code
    # The cap is set before the file is looked at.
    assert len(limits) == 1
    if code == parquet_rows._EXIT_OK:
        assert json.loads(stdout.getvalue()) == {"columns": ["a"], "data": [[1], [2]]}


def test_the_child_refuses_rows_over_its_json_limit(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(parquet_rows, "MAX_PARQUET_JSON_BYTES", 10)
    _, stdout = _child_in_process(
        monkeypatch, _parquet(pd.DataFrame({"a": list(range(100))}))
    )

    assert parquet_rows._child_main() == parquet_rows._EXIT_TOO_LARGE
    assert stdout.getvalue() == b""


def test_the_child_refuses_rows_it_runs_out_of_memory_encoding(
    monkeypatch: pytest.MonkeyPatch,
):
    class Unencodable(str):
        def encode(self, *args, **kwargs) -> bytes:
            raise MemoryError

    unencodable = SimpleNamespace(dumps=lambda *_, **__: Unencodable())
    monkeypatch.setattr(parquet_rows, "json", unencodable)
    _, stdout = _child_in_process(monkeypatch, _parquet(pd.DataFrame({"a": [1]})))

    assert parquet_rows._child_main() == parquet_rows._EXIT_TOO_LARGE
    assert stdout.getvalue() == b""


@pytest.mark.parametrize(
    "value",
    [
        Decimal("1.10"),
        Decimal("12"),
        pd.Timedelta(seconds=1.5),
        date(2026, 1, 2),
        time(3, 4, 5, 6),
        pd.Timestamp("2026-01-02T03:04:05.123456789"),
        pd.Timestamp("2026-01-02T03:04:05.5", tz="Europe/Amsterdam"),
        b"ab",
    ],
)
def test_a_cell_value_takes_the_form_the_backends_json_gives_it(value: object):
    assert json.dumps(parquet_rows._json_value(value)) == backend_json.dumps(value)


@pytest.mark.parametrize(
    "value, expected",
    [
        (np.array([1, 2]), [1, 2]),
        (
            np.array(["2026-01-02T03:04:05.123456789"], dtype="datetime64[ns]"),
            [pd.Timestamp("2026-01-02T03:04:05.123456789")],
        ),
        (pd.NaT, None),
        (pd.Interval(0, 1), "(0, 1]"),
    ],
)
def test_a_cell_value_the_backends_json_cannot_write_still_has_a_form(
    value: object, expected: object
):
    assert parquet_rows._json_value(value) == expected


def test_the_child_exits_without_interpreter_teardown():
    # Teardown can hang in pyarrow's thread pool, so the child must be gone before atexit runs.
    probe = (
        "import atexit, runpy, sys;"
        "atexit.register(sys.stderr.write, 'teardown ran');"
        "runpy.run_module('backend.util.parquet_rows', run_name='__main__')"
    )
    done = subprocess.run(
        [sys.executable, "-c", probe],
        input=_parquet(pd.DataFrame({"a": [1, 2]})),
        capture_output=True,
        timeout=60,
        check=False,
    )

    assert done.returncode == parquet_rows._EXIT_OK
    assert json.loads(done.stdout) == {"columns": ["a"], "data": [[1], [2]]}
    assert b"teardown ran" not in done.stderr


def test_a_read_fits_the_memory_cap_on_a_host_with_many_cores():
    # Arrow sizes its thread pool to the host's cores, and each thread's stack
    # counts against the cap.
    probe = (
        "import pyarrow, runpy;"
        "pyarrow.set_cpu_count(128);"
        "runpy.run_module('backend.util.parquet_rows', run_name='__main__')"
    )
    buf = io.BytesIO()
    pq.write_table(
        pa.table({f"c{i}": [i % 10] * 2000 for i in range(400)}),
        buf,
        row_group_size=100,
    )
    done = subprocess.run(
        [sys.executable, "-c", probe],
        input=buf.getvalue(),
        capture_output=True,
        timeout=60,
        check=False,
    )

    assert done.returncode == parquet_rows._EXIT_OK, done.stderr
    assert len(json.loads(done.stdout)["data"]) == 2000


def _child_in_process(
    monkeypatch: pytest.MonkeyPatch, content: bytes
) -> tuple[list[int], io.BytesIO]:
    """Run the child's code here, where coverage sees it, without setting an OS
    memory limit on the test process."""
    limits: list[int] = []
    stdout = io.BytesIO()
    monkeypatch.setattr(parquet_rows, "_limit_memory", limits.append)
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(buffer=io.BytesIO(content)))
    monkeypatch.setattr(sys, "stdout", SimpleNamespace(buffer=stdout))
    return limits, stdout


def _list_cell(length: int) -> bytes:
    buf = io.BytesIO()
    pq.write_table(pa.table({"a": [[0] * length]}), buf)
    return buf.getvalue()


def _parquet(df: pd.DataFrame) -> bytes:
    buf = io.BytesIO()
    df.to_parquet(buf, index=False)
    return buf.getvalue()
