from __future__ import annotations

import array
import importlib.util
import json
import os
import shutil
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

ASSET_DIR = Path(__file__).resolve().parents[1]
ZYGOTE_PATH = ASSET_DIR / "python" / "zygote.py"
ZYGOTE_SPAWN_C = ASSET_DIR / "zygote_spawn.c"
RUN_APP_PATH = ASSET_DIR / "run-app.sh"
ENTRYPOINT_PATH = ASSET_DIR / "entrypoint.sh"


def _load_zygote_module():
    spec = importlib.util.spec_from_file_location("autogpt_single_container_zygote", ZYGOTE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _wait_for_socket(path: Path, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.exists():
            try:
                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as probe:
                    probe.connect(str(path))
                return
            except OSError:
                pass
        time.sleep(0.05)
    raise AssertionError(f"Timed out waiting for zygote socket {path}")


def _pid_exists(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


class ZygoteSafetyTests(unittest.TestCase):
    def test_refuses_non_linux_platform(self) -> None:
        zygote = _load_zygote_module()
        with mock.patch.object(zygote.sys, "platform", "darwin"):
            server = zygote.ZygoteServer("/tmp/unused.sock", preload=(), entrypoints={})
            with self.assertRaisesRegex(RuntimeError, "only supported on Linux"):
                server.serve_forever()
            self.assertEqual(zygote.main(), 1)

    def test_assert_single_threaded_rejects_extra_thread(self) -> None:
        zygote = _load_zygote_module()
        started = threading.Event()
        release = threading.Event()

        def worker() -> None:
            started.set()
            release.wait(timeout=5.0)

        thread = threading.Thread(target=worker, daemon=True)
        thread.start()
        try:
            self.assertTrue(started.wait(timeout=2.0))
            with self.assertRaisesRegex(RuntimeError, "Refusing unsafe fork"):
                zygote.assert_single_threaded("unit-test")
        finally:
            release.set()
            thread.join(timeout=2.0)


@unittest.skipUnless(sys.platform == "linux", "Linux-only prefork zygote tests")
class ZygoteIntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = Path(tempfile.mkdtemp(prefix="zg_"))
        self.socket_path = self.temp_dir / "z.sock"
        self.helper_mod = self.temp_dir / "zg_test_entries.py"
        self.helper_mod.write_text(
            textwrap.dedent(
                """
                import os, signal, sys, time

                def echo_main():
                    sys.stdout.write(
                        f"OUT:{os.environ.get('ZG_MARKER', '')}|{os.getcwd()}|{sys.argv[1:]}\\n"
                    )
                    sys.stdout.flush()
                    sys.stderr.write("ERR:sample\\n")
                    sys.stderr.flush()
                    return int(os.environ.get("ZG_EXIT", "0"))

                def sleep_main():
                    pid_file = os.environ["ZG_PID_FILE"]
                    with open(pid_file, "w", encoding="utf-8") as f:
                        f.write(str(os.getpid()))
                        f.flush()
                    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
                    time.sleep(60)
                    return 0
                """
            ),
            encoding="utf-8",
        )
        self.extra_entrypoints = json.dumps(
            {
                "zg-echo": "zg_test_entries:echo_main",
                "zg-sleep": "zg_test_entries:sleep_main",
            }
        )
        self.spawn_bin = self.temp_dir / "autogpt-zygote-spawn"
        compiler = shutil.which("gcc") or shutil.which("cc")
        self.has_c_client = False
        if compiler is not None:
            compile_res = subprocess.run(
                [
                    compiler,
                    "-O2",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-o",
                    str(self.spawn_bin),
                    str(ZYGOTE_SPAWN_C),
                ],
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertEqual(
                compile_res.returncode,
                0,
                f"Failed to compile zygote_spawn.c:\n{compile_res.stderr}",
            )
            self.has_c_client = True

        self.zygote_proc: subprocess.Popen[str] | None = None

    def tearDown(self) -> None:
        if self.zygote_proc is not None:
            if self.zygote_proc.poll() is None:
                self.zygote_proc.terminate()
                try:
                    self.zygote_proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    self.zygote_proc.kill()
                    self.zygote_proc.wait(timeout=3.0)
            for stream in (self.zygote_proc.stdout, self.zygote_proc.stderr):
                if stream is not None:
                    stream.close()
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def _start_zygote(self) -> None:
        env = {
            **os.environ,
            "PYTHONPATH": str(self.temp_dir),
            "AUTOGPT_ZYGOTE_SOCKET": str(self.socket_path),
            "AUTOGPT_ZYGOTE_PRELOAD": "json",
            "AUTOGPT_ZYGOTE_EXTRA_ENTRYPOINTS": self.extra_entrypoints,
        }
        self.zygote_proc = subprocess.Popen(
            [sys.executable, str(ZYGOTE_PATH)],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        _wait_for_socket(self.socket_path)

    def _spawn_via_python_client(
        self, argv: list[str], cwd: Path, env: dict[str, str]
    ) -> tuple[int, str, str]:
        out_r, out_w = os.pipe()
        err_r, err_w = os.pipe()
        in_r, in_w = os.pipe()
        os.close(in_w)
        try:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
                sock.connect(str(self.socket_path))
                payload = json.dumps({"argv": argv, "cwd": str(cwd), "env": env}).encode("utf-8")
                frame = struct.pack("!I", len(payload)) + payload
                fds = array.array("i", [in_r, out_w, err_w])
                sock.sendmsg(
                    [frame],
                    [(socket.SOL_SOCKET, socket.SCM_RIGHTS, fds.tobytes())],
                )
                os.close(in_r)
                os.close(out_w)
                os.close(err_w)
                in_r = out_w = err_w = -1

                with sock.makefile("r", encoding="utf-8") as reader:
                    first = json.loads(reader.readline())
                    self.assertIn("pid", first)
                    second = json.loads(reader.readline())
                    exit_code = int(second["exit_code"])

            stdout = os.read(out_r, 65536).decode("utf-8")
            stderr = os.read(err_r, 65536).decode("utf-8")
            return exit_code, stdout, stderr
        finally:
            for fd in (in_r, out_r, out_w, err_r, err_w):
                if fd >= 0:
                    try:
                        os.close(fd)
                    except OSError:
                        pass

    def test_python_client_spawn_forwards_stdio_env_cwd_and_exit_code(self) -> None:
        self._start_zygote()
        work = self.temp_dir / "workdir"
        work.mkdir()
        code, stdout, stderr = self._spawn_via_python_client(
            ["zg-echo", "--flag", "val"],
            cwd=work,
            env={**os.environ, "ZG_MARKER": "hello-world", "ZG_EXIT": "42"},
        )
        self.assertEqual(code, 42)
        self.assertIn(f"OUT:hello-world|{work}|['--flag', 'val']", stdout)
        self.assertIn("ERR:sample", stderr)

    def test_c_client_spawn_signal_orphan_and_fallback(self) -> None:
        if not self.has_c_client:
            return
        self._start_zygote()
        work = self.temp_dir / "c_workdir"
        work.mkdir()

        # 1. Normal spawn + exit code + stdio + env + cwd
        res = subprocess.run(
            [str(self.spawn_bin), str(self.socket_path), "zg-echo", "arg1"],
            cwd=work,
            env={**os.environ, "ZG_MARKER": "from-c", "ZG_EXIT": "7"},
            capture_output=True,
            text=True,
            timeout=10,
        )
        self.assertEqual(res.returncode, 7)
        self.assertIn(f"OUT:from-c|{work}|['arg1']", res.stdout)
        self.assertIn("ERR:sample", res.stderr)

        # 2. SIGTERM forwarded cleanly to child process group
        pid_file_term = self.temp_dir / "term.pid"
        with subprocess.Popen(
            [str(self.spawn_bin), str(self.socket_path), "zg-sleep"],
            cwd=work,
            env={**os.environ, "ZG_PID_FILE": str(pid_file_term)},
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        ) as proc:
            deadline = time.monotonic() + 5.0
            while not pid_file_term.exists() and time.monotonic() < deadline:
                time.sleep(0.05)
            self.assertTrue(pid_file_term.exists(), "forked child never started")
            child_pid = int(pid_file_term.read_text(encoding="utf-8").strip())
            proc.terminate()
            self.assertEqual(proc.wait(timeout=5.0), 0)
            self.assertFalse(_pid_exists(child_pid))

        # 3. SIGKILL on wrapper causes zygote to kill child (zero orphans)
        pid_file_kill = self.temp_dir / "kill.pid"
        with subprocess.Popen(
            [str(self.spawn_bin), str(self.socket_path), "zg-sleep"],
            cwd=work,
            env={**os.environ, "ZG_PID_FILE": str(pid_file_kill)},
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        ) as proc2:
            deadline = time.monotonic() + 5.0
            while not pid_file_kill.exists() and time.monotonic() < deadline:
                time.sleep(0.05)
            self.assertTrue(pid_file_kill.exists(), "forked child 2 never started")
            child_pid2 = int(pid_file_kill.read_text(encoding="utf-8").strip())
            proc2.kill()
            proc2.wait(timeout=5.0)
            deadline = time.monotonic() + 5.0
            while _pid_exists(child_pid2) and time.monotonic() < deadline:
                time.sleep(0.05)
            self.assertFalse(
                _pid_exists(child_pid2), "orphan child survived wrapper SIGKILL"
            )

        # 4. Fallback to direct exec when socket is missing or entrypoint unknown
        fb_missing = subprocess.run(
            [
                str(self.spawn_bin),
                str(self.temp_dir / "nonexistent.sock"),
                sys.executable,
                "-c",
                "print('FALLBACK_OK')",
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
        self.assertEqual(fb_missing.returncode, 0, fb_missing.stderr)
        self.assertIn("FALLBACK_OK", fb_missing.stdout)

        fb_unknown = subprocess.run(
            [
                str(self.spawn_bin),
                str(self.socket_path),
                sys.executable,
                "-c",
                "print('UNKNOWN_OK')",
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
        self.assertEqual(fb_unknown.returncode, 0, fb_unknown.stderr)
        self.assertIn("UNKNOWN_OK", fb_unknown.stdout)

    def test_run_app_disable_flag_and_non_venv_command(self) -> None:
        ready = self.temp_dir / "ready"
        ready.write_text("ok\n", encoding="utf-8")
        res = subprocess.run(
            [
                "bash",
                str(RUN_APP_PATH),
                "test-svc",
                sys.executable,
                "-c",
                "print('DIRECT_OK')",
            ],
            env={
                **os.environ,
                "AUTOGPT_ASSET_DIR": str(ASSET_DIR),
                "AUTOGPT_RUNTIME_DIR": str(self.temp_dir),
                "AUTOGPT_READY_FILE": str(ready),
                "AUTOGPT_DISABLE_ZYGOTE": "1",
            },
            capture_output=True,
            text=True,
            timeout=10,
        )
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("DIRECT_OK", res.stdout)

    def test_entrypoint_prepares_private_zygote_socket_dir(self) -> None:
        result = subprocess.run(
            [
                "bash",
                "-Eeuo",
                "pipefail",
                "-c",
                'source "$1"; install() { printf "%s\\n" "$*"; }; prepare_directories',
                "bash",
                str(ENTRYPOINT_PATH),
            ],
            check=False,
            capture_output=True,
            encoding="utf-8",
            env={
                "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                "AUTOGPT_ASSET_DIR": str(ASSET_DIR),
            },
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(
            "-d -m 0700 -o autogpt -g autogpt /run/autogpt/zygote",
            result.stdout.splitlines(),
        )


if __name__ == "__main__":
    unittest.main()
