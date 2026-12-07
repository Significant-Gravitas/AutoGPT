import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).with_name("backend_pytest.py")


class BackendPytestTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        (self.root / "prisma.py").write_text(
            "value = 'generated client'\n", encoding="utf-8"
        )
        (self.root / "pytest.py").write_text(
            "import json, sys\n"
            "assert sys.modules['prisma'].value == 'generated client'\n"
            "def main(args):\n"
            "    assert 'backend' not in sys.modules\n"
            "    print(json.dumps(args))\n"
            "    return 7 if '--failed-test' in args else 0\n",
            encoding="utf-8",
        )

    def invoke(self, *args):
        return subprocess.run(
            [sys.executable, str(SCRIPT), *args],
            cwd=self.root,
            env=os.environ | {"PYTHONPATH": str(self.root)},
            text=True,
            capture_output=True,
            timeout=15,
        )

    def test_preloads_only_generated_code_and_preserves_pytest_arguments(self):
        arguments = ["--cov=backend", "--cov-branch", "path with spaces/test_case.py"]
        result = self.invoke(*arguments)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout), arguments)

    def test_failing_pytest_remains_a_failure(self):
        result = self.invoke("--failed-test")
        self.assertEqual(result.returncode, 7, result.stderr)

    def test_test_created_cycles_are_collected_while_dependencies_are_frozen(self):
        (self.root / "pytest.py").write_text(
            "import gc, weakref\n"
            "def main(args):\n"
            "    assert gc.isenabled()\n"
            "    assert gc.get_freeze_count() > 0\n"
            "    class Cycle: pass\n"
            "    instance = Cycle()\n"
            "    instance.self = instance\n"
            "    reference = weakref.ref(instance)\n"
            "    del instance\n"
            "    gc.collect()\n"
            "    assert reference() is None\n"
            "    return 0\n",
            encoding="utf-8",
        )
        result = self.invoke()
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_application_import_during_preload_fails_before_tests_run(self):
        (self.root / "backend.py").write_text("application = True\n", encoding="utf-8")
        (self.root / "prisma.py").write_text("import backend\n", encoding="utf-8")
        result = self.invoke()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Prisma preload imported backend code", result.stderr)
        self.assertEqual(result.stdout, "")


if __name__ == "__main__":
    unittest.main()
