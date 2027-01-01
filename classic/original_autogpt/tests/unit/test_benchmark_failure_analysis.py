import json
from datetime import datetime, timezone

from analyze_failures import FailureAnalyzer, FailurePattern

from direct_benchmark.models import ChallengeResult, StepResult
from direct_benchmark.report import ReportGenerator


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


def test_every_attempt_in_a_report_is_counted(tmp_path):
    steps = [
        StepResult(
            step_num=step_num,
            tool_name="read_file",
            tool_args={"filename": "a.txt"},
            result="No such file",
            is_error=True,
            cumulative_cost=0.5,
        )
        for step_num in (1, 2, 3)
    ]
    results = [
        ChallengeResult(
            challenge_name="ReadFile",
            config_name="one_shot/claude",
            attempt=attempt,
            success=attempt == 1,
            steps=steps[:attempt],
            n_steps=attempt,
            cost=0.5,
        )
        for attempt in (1, 2, 3)
    ]
    now = datetime.now(timezone.utc)
    report = ReportGenerator(tmp_path).generate_report(results, "x", now, now)

    analyzer = FailureAnalyzer(tmp_path, use_llm=False)
    analysis = analyzer.parse_report("one_shot", report)

    assert (analysis.passed, analysis.failed) == (1, 2)
    assert analysis.total_cost == 1.5
    second, third = analysis.failed_tests
    assert second.tool_distribution == {"read_file": 2}
    assert third.tool_distribution == {"read_file": 3}
    assert FailurePattern.TOOL_LOOP in third.patterns_detected
    assert analyzer.test_comparison["ReadFile"]["one_shot"] is second


def test_reading_several_files_at_once_is_not_a_loop(tmp_path):
    read = {"tool_name": "read_file", "result": "data", "is_error": False}

    at_once = _failed_test(tmp_path, [{**read, "step_num": 1}] * 3)
    one_by_one = _failed_test(tmp_path, [{**read, "step_num": i} for i in (1, 2, 3)])

    assert FailurePattern.TOOL_LOOP not in at_once.patterns_detected
    assert FailurePattern.TOOL_LOOP in one_by_one.patterns_detected


def test_every_command_of_a_step_is_shown(tmp_path, capsys):
    path = tmp_path / "report.json"
    steps = [
        {"step_num": 1, "tool_name": "read_file", "result": "data"},
        {"step_num": 1, "tool_name": "list_folder", "result": "files"},
        {"step_num": 2, "tool_name": "finish", "result": "done"},
    ]
    results = [{"success": False, "n_steps": 2, "cost": 0.6, "steps": steps}]
    path.write_text(json.dumps({"tests": {"ReadFile": {"results": results}}}))
    analyzer = FailureAnalyzer(tmp_path, use_llm=False)
    analyzer.strategies["one_shot"] = analyzer.parse_report("one_shot", path)

    shown = []
    for step_num in (1, 2, 3):
        analyzer._show_step_detail("one_shot", "ReadFile", step_num)
        shown.append(capsys.readouterr().out)

    first, second, third = shown
    assert "read_file" in first and "list_folder" in first and "finish" not in first
    assert "finish" in second and "list_folder" not in second
    assert "Step 3 out of range (1-2)" in third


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


def test_interactive_mode_finds_tests_by_name(tmp_path, monkeypatch, capsys):
    result = {"success": False, "n_steps": 1, "cost": 0.1}
    result["steps"] = [{"step_num": 1, "tool_name": "read_file", "result": "data"}]
    results = [{**result, "attempt": attempt} for attempt in (1, 2)]
    path = tmp_path / "report.json"
    path.write_text(json.dumps({"tests": {"ReadFile": {"results": results}}}))
    analyzer = FailureAnalyzer(tmp_path, use_llm=False)
    analyzer.strategies["one_shot"] = analyzer.parse_report("one_shot", path)
    commands = iter(
        [
            "STRATEGY One_Shot",
            "test ReadFile",
            "step One_Shot ReadFile 1",
            "step one_shot ReadFile first",
            "Quit",
        ]
    )
    monkeypatch.setattr("analyze_failures.Prompt.ask", lambda _: next(commands))

    analyzer.interactive_mode()

    output = capsys.readouterr().out
    assert "ReadFile (attempt 1)" in output and "ReadFile (attempt 2)" in output
    assert "Comparing: ReadFile" in output
    assert "Step 1 of ReadFile (attempt 1)" in output
    assert "Usage: step" in output
    assert "not found" not in output and "Unknown" not in output
    assert "#### ReadFile (attempt 2)" in analyzer.export_markdown()
