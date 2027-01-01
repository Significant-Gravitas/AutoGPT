import ast
import importlib.util
import subprocess
import sys
from pathlib import Path

import backend

BACKEND_ROOT = Path(backend.__file__).resolve().parents[1]


def run_in_fresh_process(code: str) -> None:
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=BACKEND_ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr


def test_the_copilot_executor_starts_without_pandas_and_pyarrow():
    run_in_fresh_process(
        "import sys\n"
        "import backend.copilot.executor.manager\n"
        "assert 'neo4j' in sys.modules\n"
        "assert not {'pandas', 'pyarrow'} & sys.modules.keys()\n"
    )


def test_spreadsheets_and_parquet_still_load_after_the_driver():
    run_in_fresh_process(
        "import io\n"
        "import backend\n"
        "import graphiti_core\n"
        "import pandas as pd\n"
        "from backend.util.file_content_parser import parse_file_content\n"
        "frame = pd.DataFrame({'a': [1, 2]})\n"
        "parquet = io.BytesIO()\n"
        "frame.to_parquet(parquet)\n"
        "parsed = parse_file_content(parquet.getvalue(), 'parquet', strict=True)\n"
        "assert parsed == [['a'], [1], [2]], parsed\n"
    )


def test_the_driver_has_no_optional_dependency_we_do_not_stand_in_for():
    """A driver upgrade that adds a name would fail to import it from ours."""
    spec = importlib.util.find_spec("neo4j")
    assert spec is not None and spec.origin is not None
    source = Path(spec.origin).parent / "_optional_deps" / "__init__.py"
    exported = next(
        ast.literal_eval(node.value)
        for node in ast.parse(source.read_text()).body
        if isinstance(node, ast.Assign)
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id == "__all__"
    )

    assert set(exported) == {"np", "pa", "pd"}
