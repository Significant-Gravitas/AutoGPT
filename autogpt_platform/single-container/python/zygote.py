"""Linux prefork zygote for the single-container AutoGPT appliance.

Preloads shared, strictly single-threaded Python dependencies once, freezes the
resulting objects with ``gc.freeze()``, trims the glibc heap, and forks each
backend service on demand over a private Unix domain socket with ``SCM_RIGHTS``
stdio passing.

Each forked child gets its own session/process group (``os.setsid()``) so
stopping or restarting the zygote never signals unrelated children by process
group, while the tiny ``autogpt-zygote-spawn`` wrapper under Supervisord relays
signals to the child's process group and propagates its exact exit status. If a
wrapper dies abruptly (e.g. ``SIGKILL``), the zygote detects EOF on that
wrapper's connection and kills the child's process group to prevent orphans.
"""

from __future__ import annotations

import array
import ctypes
import errno
import gc
import importlib
import importlib.metadata
import json
import logging
import os
import random
import selectors
import signal
import socket
import struct
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Callable

# Modules shared by most backend services that are verified to stay strictly
# single-threaded and open zero sockets/background threads at import time.
PRELOAD_MODULES: tuple[str, ...] = (
    "orjson",
    "pydantic",
    "pydantic_settings",
    "fastapi",
    "starlette",
    "uvicorn",
    "httpx",
    "aiohttp",
    "cryptography",
    "jwt",
    "redis",
    "redis.cluster",
    "aio_pika",
    "sqlalchemy",
    "sentry_sdk",
    "prisma",
    "prisma.models",
    "prisma.enums",
    "prisma.client",
    "backend.util.settings",
    "backend.util.service",
    "backend.data.model",
    "backend.data.block",
    "backend.data.graph",
    "backend.data.execution",
    "backend.blocks._base",
    "backend.sdk",
)

MAX_REQUEST_BYTES = 1024 * 1024
EXPECTED_STDIO_FDS = 3
PR_SET_NAME = 15

logger = logging.getLogger("autogpt.zygote")


def _os_thread_count() -> int:
    """Return the kernel thread count for this process from /proc/self/status."""
    try:
        with open("/proc/self/status", encoding="utf-8") as status_file:
            for line in status_file:
                if line.startswith("Threads:"):
                    return int(line.split()[1])
    except OSError:
        pass
    return threading.active_count()


def assert_single_threaded(context: str) -> None:
    """Refuse to proceed if more than one Python or OS thread exists."""
    py_threads = threading.active_count()
    os_threads = _os_thread_count()
    if py_threads != 1 or os_threads != 1:
        raise RuntimeError(
            f"Refusing unsafe fork ({context}): "
            f"python_threads={py_threads}, os_threads={os_threads}"
        )


def _malloc_trim() -> None:
    try:
        libc = ctypes.CDLL("libc.so.6")
        libc.malloc_trim(0)
    except (OSError, AttributeError):
        pass


def _set_process_name(name: str) -> None:
    try:
        libc = ctypes.CDLL("libc.so.6")
        encoded = name.encode("utf-8", errors="ignore")[:15] + b"\x00"
        libc.prctl(PR_SET_NAME, ctypes.c_char_p(encoded), 0, 0, 0)
    except (OSError, AttributeError):
        pass


def discover_console_entrypoints() -> dict[str, str]:
    """Return a mapping of console_script name -> 'module:attr'."""
    mapping: dict[str, str] = {}
    for ep in importlib.metadata.entry_points(group="console_scripts"):
        mapping[ep.name] = ep.value
    extra = os.environ.get("AUTOGPT_ZYGOTE_EXTRA_ENTRYPOINTS", "").strip()
    if extra:
        parsed = json.loads(extra)
        if isinstance(parsed, dict):
            for key, value in parsed.items():
                if isinstance(key, str) and isinstance(value, str):
                    mapping[key] = value
    return mapping


def _load_entrypoint(spec: str) -> Callable[[], object]:
    module_name, sep, attr_path = spec.partition(":")
    if not sep or not module_name or not attr_path:
        raise ValueError(f"Invalid entrypoint spec: {spec!r}")
    obj: object = importlib.import_module(module_name)
    for attr in attr_path.split("."):
        obj = getattr(obj, attr)
    if not callable(obj):
        raise TypeError(f"Entrypoint {spec!r} is not callable")
    return obj


def preload_modules(modules: tuple[str, ...]) -> list[str]:
    """Import shared modules while verifying strict single-threadedness."""
    loaded: list[str] = []
    assert_single_threaded("before preload")
    for mod in modules:
        try:
            importlib.import_module(mod)
        except ImportError as exc:
            logger.warning("Skipping unavailable preload module %s: %s", mod, exc)
            continue
        assert_single_threaded(f"after importing {mod}")
        loaded.append(mod)
    gc.collect()
    gc.freeze()
    _malloc_trim()
    assert_single_threaded("after gc.freeze")
    return loaded


def _recv_request(conn: socket.socket) -> tuple[dict[str, object], list[int]]:
    """Receive 4-byte length-prefixed JSON request plus 3 stdio FDs via SCM_RIGHTS."""
    fds = array.array("i")
    cmsg_space = socket.CMSG_SPACE(EXPECTED_STDIO_FDS * fds.itemsize)
    conn.settimeout(5.0)
    try:
        chunk, ancdata, _flags, _addr = conn.recvmsg(65536, cmsg_space)
        for cmsg_level, cmsg_type, cmsg_data in ancdata:
            if (
                cmsg_level == socket.SOL_SOCKET
                and cmsg_type == socket.SCM_RIGHTS
            ):
                fds.frombytes(
                    cmsg_data[: len(cmsg_data) - (len(cmsg_data) % fds.itemsize)]
                )
        if not chunk:
            raise EOFError("Client closed connection before sending request")
        buf = bytearray(chunk)
        while len(buf) < 4:
            more = conn.recv(4 - len(buf))
            if not more:
                raise EOFError("Truncated request length header")
            buf.extend(more)
        (payload_len,) = struct.unpack("!I", buf[:4])
        if payload_len == 0 or payload_len > MAX_REQUEST_BYTES:
            raise ValueError(f"Invalid request payload length: {payload_len}")
        while len(buf) < 4 + payload_len:
            remaining = 4 + payload_len - len(buf)
            more = conn.recv(min(65536, remaining))
            if not more:
                raise EOFError("Truncated request payload")
            buf.extend(more)
    except Exception:
        for fd in fds:
            try:
                os.close(fd)
            except OSError:
                pass
        raise
    finally:
        conn.settimeout(None)

    if len(fds) != EXPECTED_STDIO_FDS:
        for fd in fds:
            try:
                os.close(fd)
            except OSError:
                pass
        raise ValueError(
            f"Expected {EXPECTED_STDIO_FDS} stdio FDs via SCM_RIGHTS, got {len(fds)}"
        )

    payload = json.loads(bytes(buf[4 : 4 + payload_len]).decode("utf-8"))
    if not isinstance(payload, dict):
        for fd in fds:
            try:
                os.close(fd)
            except OSError:
                pass
        raise ValueError("Request payload must be a JSON object")
    return payload, list(fds)


def _send_json_line(conn: socket.socket, obj: dict[str, object]) -> None:
    data = (json.dumps(obj, separators=(",", ":")) + "\n").encode("utf-8")
    conn.sendall(data)


def _run_child(
    *,
    entrypoint_spec: str,
    argv: list[str],
    cwd: str,
    env: dict[str, str],
    stdio_fds: list[int],
    fds_to_close: list[int],
) -> None:
    """Execute the requested console entrypoint inside the freshly forked child."""
    try:
        try:
            signal.set_wakeup_fd(-1)
        except (ValueError, OSError):
            pass
        for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGCHLD, signal.SIGPIPE):
            try:
                signal.signal(sig, signal.SIG_DFL)
            except (ValueError, OSError):
                pass

        for fd in fds_to_close:
            try:
                os.close(fd)
            except OSError:
                pass

        os.setsid()

        # Move incoming stdio FDs above 2 first to avoid clobbering collisions.
        import fcntl

        safe_fds: list[int] = []
        for fd in stdio_fds:
            if fd <= 2:
                safe_fds.append(fcntl.fcntl(fd, fcntl.F_DUPFD_CLOEXEC, 3))
            else:
                safe_fds.append(fd)
        for fd in stdio_fds:
            if fd <= 2:
                try:
                    os.close(fd)
                except OSError:
                    pass
        for target_fd, src_fd in enumerate(safe_fds):
            os.dup2(src_fd, target_fd)
        for src_fd in set(safe_fds):
            if src_fd > 2:
                try:
                    os.close(src_fd)
                except OSError:
                    pass

        os.environ.clear()
        os.environ.update(env)
        if cwd:
            os.chdir(cwd)
        sys.argv = list(argv)
        _set_process_name(Path(argv[0]).name if argv else "autogpt-svc")
        random.seed()

        entry = _load_entrypoint(entrypoint_spec)
        result = entry()
        exit_code = result if isinstance(result, int) else 0
    except SystemExit as exc:
        if exc.code is None:
            exit_code = 0
        elif isinstance(exc.code, int):
            exit_code = exc.code
        else:
            print(exc.code, file=sys.stderr, flush=True)
            exit_code = 1
    except BaseException:
        traceback.print_exc(file=sys.stderr)
        exit_code = 1

    try:
        logging.shutdown()
    except Exception:
        pass
    try:
        sys.stdout.flush()
    except Exception:
        pass
    try:
        sys.stderr.flush()
    except Exception:
        pass
    os._exit(exit_code)


class ZygoteServer:
    """Single-threaded prefork server listening on a Unix domain socket."""

    def __init__(
        self,
        socket_path: str | Path,
        *,
        preload: tuple[str, ...] = PRELOAD_MODULES,
        entrypoints: dict[str, str] | None = None,
    ) -> None:
        self.socket_path = Path(socket_path)
        self.preload = preload
        self.entrypoints = (
            dict(entrypoints)
            if entrypoints is not None
            else discover_console_entrypoints()
        )
        self._selector = selectors.DefaultSelector()
        self._server_sock: socket.socket | None = None
        self._children: dict[int, socket.socket] = {}
        self._conn_to_pid: dict[socket.socket, int] = {}
        self._stop_requested = False
        self._wakeup_r = -1
        self._wakeup_w = -1

    def _install_signals(self) -> None:
        self._wakeup_r, self._wakeup_w = os.pipe()
        os.set_blocking(self._wakeup_r, False)
        os.set_blocking(self._wakeup_w, False)
        signal.set_wakeup_fd(self._wakeup_w, warn_on_full_buffer=False)
        signal.signal(signal.SIGCHLD, self._handle_sigchld)
        signal.signal(signal.SIGTERM, self._handle_stop_signal)
        signal.signal(signal.SIGINT, self._handle_stop_signal)
        self._selector.register(self._wakeup_r, selectors.EVENT_READ, data="wakeup")

    def _handle_sigchld(self, _signum: int, _frame: object) -> None:
        return None

    def _handle_stop_signal(self, _signum: int, _frame: object) -> None:
        self._stop_requested = True

    def _bind_socket(self) -> None:
        self.socket_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.socket_path.with_name(
            f".{self.socket_path.name}.tmp.{os.getpid()}"
        )
        for path in (tmp_path, self.socket_path):
            try:
                path.unlink()
            except FileNotFoundError:
                pass
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.bind(str(tmp_path))
        os.chmod(tmp_path, 0o600)
        sock.listen(64)
        sock.setblocking(False)
        os.replace(tmp_path, self.socket_path)
        self._server_sock = sock
        self._selector.register(sock, selectors.EVENT_READ, data="accept")

    def _accept_and_spawn(self) -> None:
        assert self._server_sock is not None
        try:
            conn, _ = self._server_sock.accept()
        except BlockingIOError:
            return
        try:
            payload, stdio_fds = _recv_request(conn)
        except Exception as exc:
            logger.warning("Rejected malformed zygote request: %s", exc)
            try:
                _send_json_line(conn, {"error": str(exc)})
            except OSError:
                pass
            conn.close()
            return

        argv = payload.get("argv")
        cwd = payload.get("cwd", "")
        env = payload.get("env")
        if (
            not isinstance(argv, list)
            or not argv
            or not all(isinstance(arg, str) for arg in argv)
            or not isinstance(cwd, str)
            or not isinstance(env, dict)
            or not all(
                isinstance(k, str) and isinstance(v, str) for k, v in env.items()
            )
        ):
            self._close_fds(stdio_fds)
            try:
                _send_json_line(conn, {"error": "invalid request fields"})
            except OSError:
                pass
            conn.close()
            return

        cmd = Path(argv[0]).name
        entrypoint_spec = self.entrypoints.get(cmd)
        if entrypoint_spec is None:
            self._close_fds(stdio_fds)
            try:
                _send_json_line(conn, {"error": f"unknown entrypoint: {cmd}"})
            except OSError:
                pass
            conn.close()
            return

        assert_single_threaded(f"before fork for {cmd}")
        sys.stdout.flush()
        sys.stderr.flush()

        fds_to_close = [conn.fileno(), self._wakeup_r, self._wakeup_w]
        selector_fd = getattr(self._selector, "fileno", None)
        if callable(selector_fd):
            fd_val = selector_fd()
            if isinstance(fd_val, int) and fd_val >= 0:
                fds_to_close.append(fd_val)
        if self._server_sock is not None:
            fds_to_close.append(self._server_sock.fileno())
        fds_to_close.extend(c.fileno() for c in self._children.values())

        pid = os.fork()
        if pid == 0:
            _run_child(
                entrypoint_spec=entrypoint_spec,
                argv=argv,
                cwd=cwd,
                env=env,
                stdio_fds=stdio_fds,
                fds_to_close=fds_to_close,
            )
            os._exit(1)

        self._close_fds(stdio_fds)
        try:
            _send_json_line(conn, {"pid": pid})
        except OSError:
            conn.close()
            self._kill_child_group(pid, signal.SIGKILL)
            return

        conn.setblocking(False)
        self._children[pid] = conn
        self._conn_to_pid[conn] = pid
        self._selector.register(conn, selectors.EVENT_READ, data="client")
        logger.info("Forked %s as pid %d", cmd, pid)

    def _handle_client_event(self, conn: socket.socket) -> None:
        pid = self._conn_to_pid.get(conn)
        try:
            data = conn.recv(64)
        except BlockingIOError:
            return
        except OSError:
            data = b""
        if data == b"":
            self._drop_client(conn)
            if pid is not None:
                logger.warning(
                    "Wrapper for pid %d disconnected; terminating child process group",
                    pid,
                )
                self._kill_child_group(pid, signal.SIGKILL)

    def _reap_children(self) -> None:
        while True:
            try:
                pid, status = os.waitpid(-1, os.WNOHANG)
            except ChildProcessError:
                break
            if pid == 0:
                break
            if os.WIFEXITED(status):
                exit_code = os.WEXITSTATUS(status)
                term_sig = 0
            elif os.WIFSIGNALED(status):
                exit_code = 128 + os.WTERMSIG(status)
                term_sig = os.WTERMSIG(status)
            else:
                exit_code = 1
                term_sig = 0
            conn = self._children.pop(pid, None)
            if conn is not None:
                self._conn_to_pid.pop(conn, None)
                try:
                    self._selector.unregister(conn)
                except (KeyError, ValueError):
                    pass
                try:
                    conn.setblocking(True)
                    _send_json_line(
                        conn, {"exit_code": exit_code, "signal": term_sig}
                    )
                except OSError:
                    pass
                finally:
                    conn.close()

    def _drop_client(self, conn: socket.socket) -> None:
        pid = self._conn_to_pid.pop(conn, None)
        if pid is not None:
            self._children.pop(pid, None)
        try:
            self._selector.unregister(conn)
        except (KeyError, ValueError):
            pass
        try:
            conn.close()
        except OSError:
            pass

    @staticmethod
    def _close_fds(fds: list[int]) -> None:
        for fd in fds:
            try:
                os.close(fd)
            except OSError:
                pass

    @staticmethod
    def _kill_child_group(pid: int, sig: int) -> None:
        try:
            os.killpg(pid, sig)
        except ProcessLookupError:
            pass
        except PermissionError:
            try:
                os.kill(pid, sig)
            except ProcessLookupError:
                pass

    def _drain_wakeup(self) -> None:
        while True:
            try:
                data = os.read(self._wakeup_r, 1024)
                if not data:
                    break
            except BlockingIOError:
                break
            except OSError as exc:
                if exc.errno in (errno.EAGAIN, errno.EWOULDBLOCK):
                    break
                break

    def _shutdown(self) -> None:
        if self._server_sock is not None:
            try:
                self._selector.unregister(self._server_sock)
            except (KeyError, ValueError):
                pass
            try:
                self._server_sock.close()
            except OSError:
                pass
            self._server_sock = None
        try:
            self.socket_path.unlink()
        except FileNotFoundError:
            pass

        for pid in list(self._children):
            self._kill_child_group(pid, signal.SIGTERM)

        deadline = time.monotonic() + 0.4
        while self._children and time.monotonic() < deadline:
            self._reap_children()
            if self._children:
                time.sleep(0.02)

        for conn in list(self._conn_to_pid):
            self._drop_client(conn)

        self._selector.close()
        try:
            signal.set_wakeup_fd(-1)
        except (ValueError, OSError):
            pass
        for fd in (self._wakeup_r, self._wakeup_w):
            if fd >= 0:
                try:
                    os.close(fd)
                except OSError:
                    pass

    def serve_forever(self) -> None:
        if sys.platform != "linux":
            raise RuntimeError("python-zygote is only supported on Linux")
        loaded = preload_modules(self.preload)
        logger.info(
            "Preloaded %d shared modules; frozen %d GC objects",
            len(loaded),
            gc.get_freeze_count(),
        )
        self._install_signals()
        self._bind_socket()
        logger.info("Listening on %s", self.socket_path)
        try:
            while not self._stop_requested:
                try:
                    events = self._selector.select(timeout=1.0)
                except InterruptedError:
                    continue
                for key, _mask in events:
                    if key.data == "wakeup":
                        self._drain_wakeup()
                        self._reap_children()
                    elif key.data == "accept":
                        self._accept_and_spawn()
                    elif key.data == "client" and isinstance(
                        key.fileobj, socket.socket
                    ):
                        self._handle_client_event(key.fileobj)
                self._reap_children()
        finally:
            self._shutdown()


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [python-zygote] %(levelname)s %(message)s",
    )
    if sys.platform != "linux":
        logger.error("python-zygote is only supported on Linux (got %s)", sys.platform)
        return 1
    socket_path = os.environ.get(
        "AUTOGPT_ZYGOTE_SOCKET", "/run/autogpt/zygote/zygote.sock"
    )
    preload_env = os.environ.get("AUTOGPT_ZYGOTE_PRELOAD")
    if preload_env is not None:
        preload = tuple(m.strip() for m in preload_env.split(",") if m.strip())
    else:
        preload = PRELOAD_MODULES
    server = ZygoteServer(socket_path, preload=preload)
    server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
