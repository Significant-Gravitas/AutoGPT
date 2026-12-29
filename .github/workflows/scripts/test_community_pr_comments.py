"""The community comment workflows run their scripts from files, and the scripts
keep their behaviour.

Each workflow checks out only its own script and loads it in one line. The
scenarios in the matching .test.cjs file run with the workflow step's own env,
and each mutant, a copy of a script with one rule broken, must fail the
scenario named beside it.
"""

import concurrent.futures
import json
import os
import pathlib
import re
import shutil
import subprocess
import tempfile
import unittest
from typing import NamedTuple, Optional

import yaml

SCRIPTS = pathlib.Path(__file__).resolve().parent
WORKFLOWS = SCRIPTS.parent
# The contributor scenarios wait out the roles service's 5-second timeout once.
NODE_TIMEOUT = 120


class Workflow(NamedTuple):
    file: str
    job: str
    module: str
    scenarios: int


INVITE = Workflow(
    "community-pr-discord-invite.yml", "invite", "community_pr_discord_invite", 19
)
CONTRIBUTOR = Workflow(
    "community-pr-contributor-role.yml",
    "comment",
    "community_pr_contributor_role",
    25,
)


class Mutant(NamedTuple):
    breaks: str
    old: str
    new: str
    caught_by: int


ADD_LABEL = "    await github.rest.issues.addLabels({ owner, repo, issue_number: pr.number, labels: [label] });\n"
INVITE_COMMENT = "    await github.rest.issues.createComment({ owner, repo, issue_number: pr.number, body });\n"
CONTRIBUTOR_COMMENT = (
    "    await github.rest.issues.createComment({\n"
    "      owner, repo, issue_number: pr.number, body: commentFor(login, merged, linked),\n"
    "    });\n"
)
ON_MASTER = "const onMaster = context.ref === 'refs/heads/master';"
WRITERS_SKIPPED = "if (await hasWriteAccess(login)) continue;"
LABEL_EXISTS_OK = "        if (error.status !== 422) throw error;\n"

MUTANTS = {
    INVITE: [
        Mutant(
            "the scan stops at 10 pages",
            "for (let page = 1; !reachedCutoff; page++) {",
            "for (let page = 1; page <= 10 && !reachedCutoff; page++) {",
            16,
        ),
        Mutant(
            "first-time authors get other wording",
            "`Thanks for your PR to AutoGPT, @${login}!`",
            "(pr.author_association === 'FIRST_TIME_CONTRIBUTOR'"
            " ? `Thanks for your first PR to AutoGPT, @${login}!`"
            " : `Thanks for your PR to AutoGPT, @${login}!`)",
            17,
        ),
        Mutant("private team members are invited", WRITERS_SKIPPED, "", 14),
        Mutant(
            "the label goes on after the comment",
            ADD_LABEL + INVITE_COMMENT,
            INVITE_COMMENT + ADD_LABEL,
            8,
        ),
        Mutant("onMaster is always true", ON_MASTER, "const onMaster = true;", 10),
        Mutant(
            "bots are not skipped",
            "if (pr.user.type === 'Bot' || team.includes(pr.author_association)) continue;",
            "if (team.includes(pr.author_association)) continue;",
            3,
        ),
        Mutant(
            "an existing label fails the run",
            LABEL_EXISTS_OK,
            "        throw error;\n",
            18,
        ),
        Mutant(
            "an author invited before the window is invited again",
            "    if (invitedBefore.length > 0) {\n"
            "      core.info(`${login} was already invited on"
            " #${invitedBefore[0].number}`);\n"
            "      continue;\n"
            "    }\n",
            "",
            19,
        ),
    ],
    CONTRIBUTOR: [
        Mutant("the threshold is ignored", "if (merged < threshold) continue;", "", 3),
        Mutant(
            "the label goes on after the comment",
            ADD_LABEL + CONTRIBUTOR_COMMENT,
            CONTRIBUTOR_COMMENT + ADD_LABEL,
            7,
        ),
        Mutant("the switch is ignored", "process.env.SWITCH !== 'on'", "false", 12),
        Mutant("private team members are told", WRITERS_SKIPPED, "", 4),
        Mutant("onMaster is always true", ON_MASTER, "const onMaster = true;", 15),
        Mutant(
            "the per-run limit applies to a dry run",
            "if (!dryRun && told >= maxComments) {",
            "if (told >= maxComments) {",
            24,
        ),
        Mutant(
            "a merge the list hasn't caught up with isn't counted",
            "return sawThisPr ? merged : merged + 1;",
            "return merged;",
            17,
        ),
        Mutant(
            "a non-boolean answer is used without a warning",
            "if (typeof answer?.linked === 'boolean') return answer.linked;",
            "return answer.linked;",
            9,
        ),
        Mutant(
            "the page limit is dropped",
            "for (; page <= maxPages && !pastWindow; page++) {",
            "for (; !pastWindow; page++) {",
            21,
        ),
        Mutant(
            "a PR closed without merging counts",
            "if (!pr.merged_at || Date.parse(pr.merged_at) < cutoff) continue;",
            "if (Date.parse(pr.merged_at) < cutoff) continue;",
            19,
        ),
        Mutant(
            "the token isn't sent",
            "          Authorization: `Bearer ${process.env.LINK_STATE_TOKEN}`,\n",
            "",
            1,
        ),
        Mutant(
            "the request has no time limit",
            "        signal: AbortSignal.timeout(5000),\n",
            "",
            1,
        ),
        Mutant(
            "an existing label fails the run",
            LABEL_EXISTS_OK,
            "        throw error;\n",
            25,
        ),
    ],
}


def load(workflow: Workflow) -> dict:
    return yaml.safe_load((WORKFLOWS / workflow.file).read_text(encoding="utf-8"))


def run_scenarios(
    node: str, workflow: Workflow, script: Optional[pathlib.Path] = None
) -> subprocess.CompletedProcess:
    """Runs the workflow's .test.cjs file against its script, or a copy of it."""
    step_env = load(workflow)["jobs"][workflow.job]["steps"][1]["env"]
    env = {**os.environ, "WORKFLOW_STEP_ENV": json.dumps(step_env)}
    env.pop("COMMUNITY_SCRIPT_PATH", None)
    if script is not None:
        env["COMMUNITY_SCRIPT_PATH"] = str(script)
    try:
        return subprocess.run(
            [
                node,
                "--test",
                "--test-reporter=tap",
                str(SCRIPTS / f"{workflow.module}.test.cjs"),
            ],
            env=env,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=NODE_TIMEOUT,
            check=False,
        )
    except subprocess.TimeoutExpired:
        raise AssertionError(
            f"{workflow.module}.test.cjs ran for more than {NODE_TIMEOUT} s"
        ) from None


class WorkflowShape(unittest.TestCase):
    def test_each_workflow_checks_out_and_loads_only_its_script(self) -> None:
        for workflow in (INVITE, CONTRIBUTOR):
            with self.subTest(workflow=workflow.file):
                spec = load(workflow)
                path = f".github/workflows/scripts/{workflow.module}.cjs"
                # PyYAML reads the bare key `on` as the boolean True (YAML 1.1).
                on = spec.get("on", spec.get(True))
                self.assertEqual(set(on), {"schedule", "workflow_dispatch"})
                inputs = on["workflow_dispatch"]["inputs"]
                self.assertEqual(list(inputs), ["dry_run"])
                self.assertEqual(inputs["dry_run"]["type"], "boolean")
                self.assertIs(inputs["dry_run"]["default"], True)
                self.assertEqual(spec["permissions"], {})
                self.assertNotIn("env", spec)
                self.assertEqual(list(spec["jobs"]), [workflow.job])

                job = spec["jobs"][workflow.job]
                self.assertEqual(
                    set(job),
                    {"if", "runs-on", "timeout-minutes", "permissions", "steps"},
                )
                self.assertEqual(job["runs-on"], "ubuntu-latest")
                self.assertEqual(
                    job["permissions"],
                    {"contents": "read", "issues": "read", "pull-requests": "write"},
                )
                self.assertEqual(len(job["steps"]), 2)
                checkout, script = job["steps"]
                self.assertEqual(set(checkout), {"uses", "with"})
                self.assertRegex(checkout["uses"], r"^actions/checkout@[0-9a-f]{40}$")
                self.assertEqual(
                    checkout["with"],
                    {
                        "persist-credentials": False,
                        "sparse-checkout": path,
                        "sparse-checkout-cone-mode": False,
                    },
                )
                self.assertRegex(
                    script["uses"], r"^actions/github-script@[0-9a-f]{40}$"
                )
                self.assertEqual(
                    script["with"],
                    {
                        "script": f"await require('./{path}')"
                        "({ github, context, core });\n"
                    },
                )
                self.assertTrue((SCRIPTS / f"{workflow.module}.cjs").is_file())

    def test_only_the_contributor_script_gets_a_secret(self) -> None:
        invite = (WORKFLOWS / INVITE.file).read_text(encoding="utf-8")
        self.assertNotRegex(invite, r"(?i)\bsecrets\b")
        contributor = (WORKFLOWS / CONTRIBUTOR.file).read_text(encoding="utf-8")
        self.assertEqual(len(re.findall(r"(?i)\bsecrets\b", contributor)), 1)
        env = yaml.safe_load(contributor)["jobs"][CONTRIBUTOR.job]["steps"][1]["env"]
        self.assertEqual(
            env["LINK_STATE_TOKEN"], "${{ secrets.ROLES_LINK_STATE_TOKEN }}"
        )
        self.assertEqual(env["LINK_STATE_URL"], "https://roles.agpt.co/link-state")

    def test_the_values_that_decide_a_real_run_are_unchanged(self) -> None:
        # The scenarios set SWITCH and DRY_RUN_INPUT themselves, so pin the
        # workflows' own values here, with the job's condition and limits.
        gates = {
            INVITE: (
                "community-discord-invite",
                "github.repository == 'Significant-Gravitas/AutoGPT'",
            ),
            CONTRIBUTOR: (
                "community-contributor-role",
                "github.repository == 'Significant-Gravitas/AutoGPT' && "
                "(vars.DISCORD_CONTRIBUTOR_COMMENT == 'on' || "
                "(github.event_name == 'workflow_dispatch' && inputs.dry_run))",
            ),
        }
        for workflow, (group, condition) in gates.items():
            with self.subTest(workflow=workflow.file):
                spec = load(workflow)
                self.assertEqual(
                    spec["concurrency"], {"group": group, "cancel-in-progress": False}
                )
                job = spec["jobs"][workflow.job]
                self.assertEqual(job["if"], condition)
                self.assertEqual(job["timeout-minutes"], 10)
                env = job["steps"][1]["env"]
                self.assertEqual(env["DRY_RUN_INPUT"], "${{ inputs.dry_run }}")
                switch = env.get("SWITCH")
                if workflow is CONTRIBUTOR:
                    self.assertEqual(switch, "${{ vars.DISCORD_CONTRIBUTOR_COMMENT }}")
                else:
                    self.assertIsNone(switch)

    def test_the_scripts_load_no_other_code(self) -> None:
        for workflow in (INVITE, CONTRIBUTOR):
            with self.subTest(module=workflow.module):
                source = (SCRIPTS / f"{workflow.module}.cjs").read_text(
                    encoding="utf-8"
                )
                self.assertNotRegex(source, r"\b(require|import)\s*\(")


class Scenarios(unittest.TestCase):
    def setUp(self) -> None:
        node = shutil.which("node")
        if node is None:
            if os.environ.get("GITHUB_ACTIONS"):
                self.fail("node is not installed, so the scenarios can't run")
            self.skipTest("node is not installed")
        self.node = node

    def test_the_scenarios_pass_with_each_workflows_env(self) -> None:
        version = subprocess.run(
            [self.node, "--version"],
            capture_output=True,
            encoding="utf-8",
            timeout=30,
            check=True,
        )
        print(f"node {version.stdout.strip()}")
        for workflow in (INVITE, CONTRIBUTOR):
            with self.subTest(module=workflow.module):
                result = run_scenarios(self.node, workflow)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertRegex(result.stdout, rf"(?m)^# pass {workflow.scenarios}$")

    def test_each_mutant_fails_its_scenario(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
                runs = []
                for workflow, mutants in MUTANTS.items():
                    source = (SCRIPTS / f"{workflow.module}.cjs").read_text(
                        encoding="utf-8"
                    )
                    for number, mutant in enumerate(mutants):
                        self.assertEqual(source.count(mutant.old), 1, mutant.breaks)
                        copy = pathlib.Path(folder) / f"{workflow.module}_{number}.cjs"
                        copy.write_text(
                            source.replace(mutant.old, mutant.new), encoding="utf-8"
                        )
                        run = pool.submit(run_scenarios, self.node, workflow, copy)
                        runs.append((mutant, run))
                for mutant, run in runs:
                    with self.subTest(mutant=mutant.breaks):
                        self.assertRegex(
                            run.result().stdout,
                            rf"(?m)^not ok \d+ - {mutant.caught_by}\. ",
                            f"scenario {mutant.caught_by} still passes",
                        )


if __name__ == "__main__":
    unittest.main()
