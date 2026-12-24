"""Classic CI reaches Claude only through workload identity federation.

The repository stores no Anthropic key. Jobs exchange their GitHub OIDC token
for a short-lived Claude API token through the classic-ci-claude-token action.
The federation rule behind it accepts only the classic-* workflows, only on
pull requests and on dev and master, and mints tokens in a workspace with its
own spend limit. These tests keep the workflows inside that rule:

- no stored Anthropic key;
- tokens only in classic-* workflows, in jobs that can't do anything else;
- no token for a fork or Dependabot pull request or another branch;
- the token only in the environment of the steps that call Claude;
- unit tests still run when the exchange fails, while jobs that only call
  Claude fail on it;
- paid runs skipped for docs-only changes, scheduled at most weekly, and the
  regression run kept to weekly runs, pushes to master and manual runs.
"""

from __future__ import annotations

import ast
import json
import pathlib
import re
import unittest

import yaml

REPO = pathlib.Path(__file__).resolve().parents[3]
WORKFLOWS = REPO / ".github/workflows"
ACTION = REPO / ".github/actions/classic-ci-claude-token/action.yml"
ACTION_REF = "$/.github/actions/classic-ci-claude-token"
README_WORKFLOW = WORKFLOWS / "readme-translation-sync.yml"
TOKEN_OUTPUT = "${{ steps.claude.outputs.token }}"
REPOSITORY = "Significant-Gravitas/AutoGPT"

# The runs (named in TOKEN_RUNS below) each job that calls Claude spends on.
EVERY_TOKEN_RUN_BUT_WEEKLY = {
    "pull request from this repository",
    "push to dev",
    "push to master",
    "manual run on dev",
}
SPENDS_ON = {
    ("classic-autogpt-ci.yml", "test"): EVERY_TOKEN_RUN_BUT_WEEKLY,
    ("classic-autogpts-ci.yml", "serve-agent-protocol"): EVERY_TOKEN_RUN_BUT_WEEKLY,
    ("classic-benchmark-ci.yml", "benchmark-tests"): EVERY_TOKEN_RUN_BUT_WEEKLY,
    ("classic-benchmark-ci.yml", "regression-tests"): {
        "push to master",
        "weekly run",
        "manual run on dev",
    },
    ("classic-forge-ci.yml", "test"): EVERY_TOKEN_RUN_BUT_WEEKLY,
}
CLAUDE_JOBS = set(SPENDS_ON)
# Jobs that also run unit tests. A failed exchange mustn't stop those, so their
# token step carries on and the live Claude tests skip. Jobs that only call
# Claude fail instead, which is how a broken federation rule shows up.
UNIT_TEST_JOBS = {("classic-autogpt-ci.yml", "test"), ("classic-forge-ci.yml", "test")}


def load(path: pathlib.Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def triggers(workflow: dict) -> dict:
    # PyYAML reads the bare key `on` as True.
    return workflow.get("on", workflow.get(True)) or {}


def token_steps():
    """(workflow path, job id, job, step) for each step that gets a token."""
    for path in sorted(WORKFLOWS.glob("*.yml")):
        for job_id, job in (load(path).get("jobs") or {}).items():
            for step in job.get("steps") or []:
                if step.get("uses") == ACTION_REF:
                    yield path, job_id, job, step


# --- The gates' GitHub expressions -------------------------------------------
# The gates use only ==, !=, &&, || and parentheses over github.* values and
# quoted strings. This evaluates that subset and refuses anything else, so a
# gate written differently fails these tests until someone reads it.

GITHUB_VALUE = re.compile(r"\bgithub(?:\.[A-Za-z_]+)+")


def evaluate(expression: str, context: dict) -> bool:
    expression = " ".join(expression.split())
    wrapped = re.fullmatch(r"\$\{\{(.*)\}\}", expression)
    if wrapped:
        expression = wrapped.group(1)
    values: list[str] = []

    def placeholder(match: re.Match[str]) -> str:
        value: object = context
        for part in match.group(0).split(".")[1:]:
            value = value.get(part, "") if isinstance(value, dict) else ""
        values.append(str(value))
        return f"_{len(values) - 1}"

    python = GITHUB_VALUE.sub(placeholder, expression)
    python = python.replace("&&", " and ").replace("||", " or ")
    return bool(_value(ast.parse(python.strip(), mode="eval").body, values))


def _value(node: ast.AST, values: list[str]) -> object:
    if isinstance(node, ast.BoolOp):
        results = [_value(item, values) for item in node.values]
        return all(results) if isinstance(node.op, ast.And) else any(results)
    if isinstance(node, ast.Compare) and len(node.ops) == 1:
        left = _value(node.left, values)
        right = _value(node.comparators[0], values)
        if isinstance(node.ops[0], ast.Eq):
            return left == right
        if isinstance(node.ops[0], ast.NotEq):
            return left != right
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.Name) and re.fullmatch(r"_\d+", node.id):
        return values[int(node.id[1:])]
    raise ValueError(f"not an expression these gates use: {ast.dump(node)}")


def gate_allows(job: dict, step: dict, context: dict) -> bool:
    """Whether the token step runs: its job's `if` and its own must both pass."""
    return all(
        evaluate(condition, context)
        for condition in (job.get("if"), step.get("if"))
        if condition
    )


def pull_request(head_repository: str, author: str) -> dict:
    return {
        "event_name": "pull_request",
        "ref": "refs/pull/1/merge",
        "repository": REPOSITORY,
        "event": {
            "pull_request": {
                "head": {"repo": {"full_name": head_repository}},
                "user": {"login": author},
            }
        },
    }


def run(event_name: str, ref: str) -> dict:
    return {"event_name": event_name, "ref": ref, "repository": REPOSITORY}


# Runs the federation rule rejects, or that shouldn't spend.
NO_TOKEN = {
    "fork pull request": pull_request("someone/AutoGPT", "someone"),
    "Dependabot pull request": pull_request(REPOSITORY, "dependabot[bot]"),
    "push to a ci-test branch": run("push", "refs/heads/ci-test-claude"),
    "push to a feature branch": run("push", "refs/heads/feature"),
    "manual run on a feature branch": run("workflow_dispatch", "refs/heads/feature"),
}

# Runs the rule accepts; SPENDS_ON says which of them each job spends on.
# The schedule always runs on master, the default branch.
TOKEN_RUNS = {
    "pull request from this repository": pull_request(REPOSITORY, "a-maintainer"),
    "push to dev": run("push", "refs/heads/dev"),
    "push to master": run("push", "refs/heads/master"),
    "weekly run": run("schedule", "refs/heads/master"),
    "manual run on dev": run("workflow_dispatch", "refs/heads/dev"),
}


class NoStoredKey(unittest.TestCase):
    def test_no_workflow_or_action_reads_an_anthropic_or_claude_secret(self) -> None:
        files = [*WORKFLOWS.glob("*.y*ml"), *REPO.glob(".github/actions/*/action.y*ml")]
        stored = re.compile(r"secrets\.\w*(ANTHROPIC|CLAUDE)", re.IGNORECASE)
        offenders = [
            str(path.relative_to(REPO))
            for path in files
            if stored.search(path.read_text(encoding="utf-8"))
        ]
        self.assertEqual(offenders, [])


class WhoGetsAToken(unittest.TestCase):
    def test_exactly_the_classic_claude_jobs_get_one(self) -> None:
        found = {(path.name, job_id) for path, job_id, _, _ in token_steps()}
        self.assertEqual(found, CLAUDE_JOBS)
        # The rule's condition accepts only .github/workflows/classic-*.
        self.assertTrue(all(name.startswith("classic-") for name, _ in found))

    def test_token_jobs_can_read_contents_and_mint_a_token_only(self) -> None:
        for path, job_id, job, step in token_steps():
            with self.subTest(workflow=path.name, job=job_id):
                self.assertEqual(
                    job.get("permissions"), {"contents": "read", "id-token": "write"}
                )
                self.assertEqual(step.get("id"), "claude")

    def test_no_other_classic_job_can_mint_an_oidc_token(self) -> None:
        for path in sorted(WORKFLOWS.glob("classic-*.yml")):
            workflow = load(path)
            with self.subTest(workflow=path.name):
                self.assertIsInstance(workflow.get("permissions", {}), dict)
                self.assertNotIn("id-token", workflow.get("permissions") or {})
                for job_id, job in workflow["jobs"].items():
                    permissions = job.get("permissions") or {}
                    self.assertIsInstance(permissions, dict)
                    if permissions.get("id-token"):
                        self.assertIn((path.name, job_id), CLAUDE_JOBS)

    def test_no_token_for_forks_dependabot_or_other_branches(self) -> None:
        for path, job_id, job, step in token_steps():
            for scenario, context in NO_TOKEN.items():
                with self.subTest(workflow=path.name, job=job_id, run=scenario):
                    self.assertFalse(gate_allows(job, step, context))

    def test_claude_jobs_get_a_token_where_they_should(self) -> None:
        for path, job_id, job, step in token_steps():
            on = triggers(load(path))
            for scenario, context in TOKEN_RUNS.items():
                if context["event_name"] not in on:
                    continue  # this workflow never starts on that event
                with self.subTest(workflow=path.name, job=job_id, run=scenario):
                    self.assertEqual(
                        gate_allows(job, step, context),
                        scenario in SPENDS_ON[(path.name, job_id)],
                    )

    def test_only_unit_test_jobs_carry_on_after_a_failed_exchange(self) -> None:
        for path, job_id, _, step in token_steps():
            with self.subTest(workflow=path.name, job=job_id):
                self.assertIs(
                    step.get("continue-on-error", False),
                    (path.name, job_id) in UNIT_TEST_JOBS,
                )


class TheTokenStaysInTheClaudeSteps(unittest.TestCase):
    def test_only_run_steps_get_it_and_only_as_anthropic_auth_token(self) -> None:
        for path in sorted(WORKFLOWS.glob("*.yml")):
            for job_id, job in (load(path).get("jobs") or {}).items():
                for step in job.get("steps") or []:
                    text = json.dumps(step)
                    if "steps.claude.outputs" not in text:
                        continue
                    with self.subTest(workflow=path.name, job=job_id, step=step.get("name")):
                        # A run step, not someone else's action, and only through
                        # its environment, never expanded into the script.
                        self.assertIn("run", step)
                        self.assertEqual(
                            (step.get("env") or {}).get("ANTHROPIC_AUTH_TOKEN"),
                            TOKEN_OUTPUT,
                        )
                        self.assertEqual(text.count("steps.claude.outputs"), 1)


class TheAction(unittest.TestCase):
    def setUp(self) -> None:
        steps = load(ACTION)["runs"]["steps"]
        self.assertEqual(len(steps), 1)
        self.step = steps[0]

    def test_it_exchanges_once_and_masks_both_tokens_first(self) -> None:
        self.assertRegex(self.step["uses"], r"^actions/github-script@[0-9a-f]{40}$")
        script = self.step["with"]["script"]
        self.assertIn("core.getIDToken('https://api.anthropic.com')", script)
        self.assertEqual(script.count("fetch("), 1)
        self.assertIn("redirect: 'error'", script)
        for call in (
            "core.setSecret(assertion)",
            "core.setSecret(token)",
            "core.setOutput('token', token)",
        ):
            self.assertIn(call, script)
        self.assertLess(script.index("core.setSecret(assertion)"), script.index("fetch("))
        self.assertLess(
            script.index("core.setSecret(token)"),
            script.index("core.setOutput('token', token)"),
        )
        self.assertNotIn("${{", script)

    def test_it_uses_its_own_rule_and_workspace(self) -> None:
        env = self.step["env"]
        readme = next(
            step["env"]
            for step in load(README_WORKFLOW)["jobs"]["translate"]["steps"]
            if step.get("id") == "claude-token"
        )
        self.assertRegex(env["FEDERATION_RULE_ID"], r"^fdrl_[A-Za-z0-9]+$")
        self.assertRegex(env["WORKSPACE_ID"], r"^wrkspc_[A-Za-z0-9]+$")
        self.assertRegex(env["SERVICE_ACCOUNT_ID"], r"^svac_[A-Za-z0-9]+$")
        # The README rule accepts only dev and is enabled in every workspace.
        # Classic's accepts pull requests too, so it must be a separate rule
        # bound to its own workspace, in the same organization.
        self.assertNotEqual(env["FEDERATION_RULE_ID"], readme["FEDERATION_RULE_ID"])
        self.assertNotEqual(env["WORKSPACE_ID"], readme["WORKSPACE_ID"])
        self.assertEqual(env["ORGANIZATION_ID"], readme["ORGANIZATION_ID"])


class PaidRuns(unittest.TestCase):
    def test_claude_workflows_skip_docs_only_changes(self) -> None:
        for name in sorted({name for name, _ in CLAUDE_JOBS}):
            on = triggers(load(WORKFLOWS / name))
            for event in ("push", "pull_request"):
                with self.subTest(workflow=name, event=event):
                    paths = on[event]["paths"]
                    # A negative pattern excludes only what the patterns before
                    # it matched, so it has to come last.
                    self.assertEqual(paths[-1], "!**/*.md")
                    self.assertIn(".github/actions/classic-ci-claude-token/**", paths)

    def test_the_regression_run_has_a_weekly_and_a_manual_trigger(self) -> None:
        on = triggers(load(WORKFLOWS / "classic-benchmark-ci.yml"))
        self.assertEqual(len(on["schedule"]), 1)
        self.assertIn("workflow_dispatch", on)

    def test_claude_workflows_run_on_a_schedule_at_most_weekly(self) -> None:
        for name in sorted({name for name, _ in CLAUDE_JOBS}):
            for entry in triggers(load(WORKFLOWS / name)).get("schedule") or []:
                with self.subTest(workflow=name, cron=entry["cron"]):
                    minute, hour, day, month, weekday = entry["cron"].split()
                    # One fixed minute, hour and weekday, on any date.
                    self.assertTrue(
                        all(field.isdigit() for field in (minute, hour, weekday))
                    )
                    self.assertEqual((day, month), ("*", "*"))


if __name__ == "__main__":
    unittest.main()
