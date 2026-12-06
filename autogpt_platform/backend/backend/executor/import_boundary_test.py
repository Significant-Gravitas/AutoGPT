import subprocess
import sys
import unittest
from pathlib import Path


class ExecutorImportTest(unittest.TestCase):
    def test_package_import_does_not_load_service_implementations(self):
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                """
import importlib
import importlib.abc
import sys


class RejectServiceImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname in {"backend.executor.manager", "backend.executor.scheduler"}:
            raise AssertionError(f"Unexpected service import: {fullname}")
        return None


sys.meta_path.insert(0, RejectServiceImports())
importlib.import_module("backend.executor")
""",
            ],
            cwd=Path(__file__).resolve().parents[2],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
