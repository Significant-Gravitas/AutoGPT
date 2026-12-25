import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from analyze_failures import FailureAnalyzer, FailurePattern


def _failed_test(tmp_path, steps):
    report = {
        "tests": {
            "ReadFile": {
                "results": [
                    {
                        "success": False,
                        "n_steps": len(steps),
                        "cost": 0.6,
                        "steps": steps,
                    }
                ]
            }
        }
    }
    path = tmp_path / "report.json"
    path.write_text(json.dumps(report))
    analyzer = FailureAnalyzer(tmp_path, use_llm=False)
    return analyzer.parse_report("one_shot", path).failed_tests[0]


def test_parse_flat_step_fields_from_report_generator(tmp_path):
    failed = _failed_test(
        tmp_path,
        [
            {
                "step_num": 1,
                "tool_name": "write_file",
                "tool_args": {"path": "a.txt"},
                "result": "ok",
                "is_error": False,
                "cost": 0.1,
            },
            {
                "step_num": 2,
                "tool_name": "execute_python",
                "tool_args": {},
                "result": "boom",
                "is_error": True,
                "cost": 0.2,
            },
            {
                "step_num": 3,
                "tool_name": "read_file",
                "tool_args": {},
                "result": "data",
                "is_error": False,
                "cost": 0.3,
            },
        ],
    )

    assert [step.tool_name for step in failed.steps] == [
        "write_file",
        "execute_python",
        "read_file",
    ]
    assert failed.steps[0].tool_args == {"path": "a.txt"}
    assert failed.steps[1].tool_result == {"status": "error", "result": "boom"}
    assert failed.steps[2].cumulative_cost == 0.3
    assert FailurePattern.TOOL_LOOP not in failed.patterns_detected


def test_parse_legacy_additional_output_steps(tmp_path):
    failed = _failed_test(
        tmp_path,
        [
            {
                "additional_output": {
                    "use_tool": {"name": "write_file", "arguments": {"path": "b.txt"}},
                    "last_action": {"result": {"status": "error"}},
                    "task_cumulative_cost": 0.5,
                }
            }
        ],
    )

    assert failed.steps[0].tool_name == "write_file"
    assert failed.steps[0].tool_args == {"path": "b.txt"}
    assert failed.steps[0].cumulative_cost == 0.5
