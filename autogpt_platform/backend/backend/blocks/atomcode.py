"""Execute tasks with AtomCode in an E2B sandbox.

AtomCode is an MIT-licensed terminal coding agent. It runs headless with
``atomcode -p "<prompt>"`` and reads its model provider from
``ATOMCODE_API_KEY`` / ``ATOMCODE_BASE_URL`` / ``ATOMCODE_MODEL``, so a sandbox
needs no interactive login.
"""

import shlex
from typing import TYPE_CHECKING, Literal, Optional

from e2b import AsyncSandbox as BaseAsyncSandbox
from e2b import CommandExitException, SandboxState
from e2b.exceptions import (
    AuthenticationException,
    NotFoundException,
    TimeoutException,
)
from pydantic import SecretStr

from backend.blocks._base import (
    DEFAULT_BLOCK_EXECUTION_TIMEOUT_SECONDS,
    Block,
    BlockCategory,
    BlockOutput,
    BlockSchemaInput,
    BlockSchemaOutput,
)
from backend.blocks._person import PersonUse
from backend.data.block import BlockInput
from backend.data.model import (
    APIKeyCredentials,
    CredentialsField,
    CredentialsMetaInput,
    NodeExecutionStats,
    SchemaField,
)
from backend.integrations.credential_scope import acting_team_expert_id
from backend.integrations.credentials_store import is_system_credential
from backend.integrations.providers import ProviderName
from backend.util.e2b_network import (
    EgressOwner,
    connect_sandbox,
    create_sandbox,
    hold_sandbox,
    kill_sandbox,
    release_sandbox,
    uses_platform_e2b_key,
)
from backend.util.sandbox_files import (
    SandboxFileOutput,
    extract_and_store_sandbox_files,
)
from backend.util.sandbox_metadata import SandboxMetadata, owned_by_user
from backend.util.sandbox_output import run_sandbox_command

if TYPE_CHECKING:
    from backend.executor.utils import ExecutionContext

# The published installer. The npm package is the same binary; the curl route
# additionally works on images without Node.js. It is saved before it runs: piped
# into `sh`, a failed download is an empty script, which succeeds.
ATOMCODE_INSTALL_CMD = (
    "curl -fsSL https://raw.atomgit.com/atomgit_atomcode/atomcode/raw/main/scripts/install.sh "
    "-o /tmp/install-atomcode.sh && sh /tmp/install-atomcode.sh"
)

OWN_ATOMCODE_KEY_REQUIRED = (
    "AtomCode needs your own model API key. Platform credits can't pay for it: "
    "add a provider key under Integrations and pick it here."
)


class AtomCodeExecutionError(Exception):
    """AtomCode run failure, carrying the sandbox id so it can be cleaned up."""

    def __init__(self, message: str, sandbox_id: str = ""):
        super().__init__(message)
        self.sandbox_id = sandbox_id


# Failures the user can act on. The SDK raises CommandExitException for a command
# that exits non-zero. Anything else is reported as a platform fault.
_USER_FAILURES = (
    CommandExitException,
    NotFoundException,
    PermissionError,
    TimeoutException,
    ValueError,
)


TEST_E2B_CREDENTIALS = APIKeyCredentials(
    id="01234567-89ab-cdef-0123-456789abcdef",
    provider="e2b",
    api_key=SecretStr("mock-e2b-api-key"),
    title="Mock E2B API key",
    expires_at=None,
)
TEST_E2B_CREDENTIALS_INPUT = {
    "provider": TEST_E2B_CREDENTIALS.provider,
    "id": TEST_E2B_CREDENTIALS.id,
    "type": TEST_E2B_CREDENTIALS.type,
    "title": TEST_E2B_CREDENTIALS.title,
}

TEST_ATOMCODE_CREDENTIALS = APIKeyCredentials(
    id="8f3c2b41-5d6e-4f7a-9b0c-1d2e3f4a5b6c",
    provider="atomcode",
    api_key=SecretStr("mock-atomcode-api-key"),
    title="Mock AtomCode provider API key",
    expires_at=None,
)
TEST_ATOMCODE_CREDENTIALS_INPUT = {
    "provider": TEST_ATOMCODE_CREDENTIALS.provider,
    "id": TEST_ATOMCODE_CREDENTIALS.id,
    "type": TEST_ATOMCODE_CREDENTIALS.type,
    "title": TEST_ATOMCODE_CREDENTIALS.title,
}

TEST_INPUT = {
    "e2b_credentials": TEST_E2B_CREDENTIALS_INPUT,
    "atomcode_credentials": TEST_ATOMCODE_CREDENTIALS_INPUT,
    "prompt": "Create a hello world HTML file",
    "timeout": 300,
    "setup_commands": [],
    "working_directory": "/home/user",
    "model": "",
    "base_url": "",
    "resume_session": "",
    "sandbox_id": "",
    "dispose_sandbox": True,
}

TEST_OUTPUT = [
    ("response", "Created index.html with hello world content"),
    (
        "files",
        [
            {
                "path": "/home/user/index.html",
                "relative_path": "index.html",
                "name": "index.html",
                "content": "<html>Hello World</html>",
                "workspace_ref": None,
            }
        ],
    ),
    ("sandbox_id", None),
]

TEST_MOCK = {
    "execute_atomcode": lambda *args, **kwargs: (
        "Created index.html with hello world content",
        [
            SandboxFileOutput(
                path="/home/user/index.html",
                relative_path="index.html",
                name="index.html",
                content="<html>Hello World</html>",
                workspace_ref=None,
            )
        ],
        "sandbox_id",
    ),
}


class AtomCodeBlock(Block):
    """
    Execute tasks using AtomCode in an E2B sandbox.

    AtomCode reads, edits, runs, and self-verifies inside the sandbox, so a
    task can install packages and run commands without touching the caller's
    machine.
    """

    # Goes back to a box only when it was made for the same expert.
    person_use = PersonUse.NOTHING_OF_THEIRS

    direct_run_timeout_seconds = DEFAULT_BLOCK_EXECUTION_TIMEOUT_SECONDS

    DEFAULT_TEMPLATE = "base"

    class Input(BlockSchemaInput):
        e2b_credentials: CredentialsMetaInput[
            Literal[ProviderName.E2B], Literal["api_key"]  # noqa: F821
        ] = CredentialsField(
            description=(
                "API key for the E2B platform to create the sandbox. "
                "Get one on the [e2b website](https://e2b.dev/docs)"
            ),
        )

        atomcode_credentials: CredentialsMetaInput[
            Literal[ProviderName.ATOMCODE], Literal["api_key"]  # noqa: F821
        ] = CredentialsField(
            description=(
                "API key for the OpenAI-compatible model provider that powers "
                "AtomCode. Platform credits can't be used here."
            ),
        )

        prompt: str = SchemaField(
            description=(
                "The task or instruction for AtomCode to execute. AtomCode can "
                "create files, install packages, run commands, and perform "
                "complex coding tasks."
            ),
            placeholder="Create a hello world index.html file",
            default="",
            advanced=False,
        )

        timeout: int = SchemaField(
            description="Sandbox timeout in seconds.",
            default=300,
            advanced=True,
        )

        setup_commands: list[str] = SchemaField(
            description="Optional shell commands to run before AtomCode starts.",
            default_factory=list,
            advanced=True,
        )

        working_directory: str = SchemaField(
            description="Working directory for AtomCode to operate in.",
            default="/home/user",
            advanced=True,
        )

        model: str = SchemaField(
            description=(
                "Model id for AtomCode (`--model`). Leave empty to use the "
                "provider default."
            ),
            default="",
            advanced=True,
        )

        base_url: str = SchemaField(
            description=(
                "OpenAI-compatible base URL for the provider "
                "(`ATOMCODE_BASE_URL`). Leave empty for the provider default."
            ),
            default="",
            advanced=True,
        )

        resume_session: str = SchemaField(
            description=(
                "Session to resume (`--resume`). Leave empty for a new session. "
                "AtomCode has no create-with-id flag, so a fresh run's session "
                "id is not reported back."
            ),
            default="",
            advanced=True,
        )

        sandbox_id: str = SchemaField(
            description=(
                "Sandbox id to reconnect to. Required when resuming a session "
                "in the sandbox the session lives in."
            ),
            default="",
            advanced=True,
        )

        dispose_sandbox: bool = SchemaField(
            description=(
                "Whether to dispose of the sandbox after execution. Set to "
                "False to keep it for a later continuation."
            ),
            default=True,
            advanced=True,
        )

    class Output(BlockSchemaOutput):
        response: str = SchemaField(
            description="The output/response from AtomCode execution"
        )
        files: list[SandboxFileOutput] = SchemaField(
            description=(
                "Files created/modified by AtomCode during this execution. "
                "Binary files carry a placeholder in `content`; use "
                "`workspace_ref` to access them."
            )
        )
        sandbox_id: Optional[str] = SchemaField(
            description=("Id of the sandbox. None when dispose_sandbox was True."),
            default=None,
        )
        error: str = SchemaField(description="Error message if execution failed")

    def __init__(self):
        super().__init__(
            id="b7f1c9a2-4e3d-4a8b-9c1f-2d5e7a90b3c6",
            capability_kind="primitive",
            description=(
                "Execute tasks using AtomCode in an E2B sandbox. AtomCode "
                "reads, edits, runs, and self-verifies, so it can create files, "
                "install tools, and perform complex coding tasks autonomously."
            ),
            categories={BlockCategory.DEVELOPER_TOOLS, BlockCategory.AI},
            input_schema=AtomCodeBlock.Input,
            output_schema=AtomCodeBlock.Output,
            test_credentials={
                "e2b_credentials": TEST_E2B_CREDENTIALS,
                "atomcode_credentials": TEST_ATOMCODE_CREDENTIALS,
            },
            test_input=TEST_INPUT,
            test_output=TEST_OUTPUT,
            test_mock=TEST_MOCK,
        )

    async def execute_atomcode(
        self,
        e2b_api_key: str,
        atomcode_credentials: APIKeyCredentials,
        prompt: str,
        timeout: int,
        setup_commands: list[str],
        working_directory: str,
        model: str,
        base_url: str,
        resume_session: str,
        existing_sandbox_id: str,
        dispose_sandbox: bool,
        execution_context: "ExecutionContext",
        pause_when_kept: bool = False,
    ) -> tuple[str, list[SandboxFileOutput], str]:
        """Run one AtomCode task in an E2B sandbox.

        Returns (response, files, sandbox_id).
        """
        if resume_session and not existing_sandbox_id:
            raise ValueError(
                "sandbox_id is required when resuming a session: the session "
                "state lives in the original sandbox."
            )

        sandbox = None
        sandbox_id = ""
        ready = False
        held = ""
        egress_owner = EgressOwner(
            kind="block",
            id=execution_context.user_id or "anonymous",
            user_id=execution_context.user_id,
        )

        # The provider key reaches the sandbox as an env var, the same way
        # AtomCode is configured on a workstation. It is not the caller's
        # platform credential, so nothing else in the run depends on it.
        atomcode_env = {
            "ATOMCODE_API_KEY": atomcode_credentials.api_key.get_secret_value()
        }
        if base_url:
            atomcode_env["ATOMCODE_BASE_URL"] = base_url
        if model:
            atomcode_env["ATOMCODE_MODEL"] = model

        try:
            if existing_sandbox_id:
                info = await BaseAsyncSandbox.get_info(
                    existing_sandbox_id, api_key=e2b_api_key
                )
                if not owned_by_user(
                    info.metadata,
                    execution_context.user_id,
                    kind="atomcode",
                    teams_expert=acting_team_expert_id(),
                ):
                    raise PermissionError(
                        f"Sandbox {existing_sandbox_id} does not belong to this "
                        "user, or is not an AtomCode sandbox"
                    )
                if pause_when_kept and not dispose_sandbox:
                    held = existing_sandbox_id
                    await hold_sandbox(held)
                sandbox = await connect_sandbox(
                    BaseAsyncSandbox,
                    existing_sandbox_id,
                    egress_owner,
                    resumes=bool(held) or info.state != SandboxState.RUNNING,
                    api_key=e2b_api_key,
                    timeout=timeout,
                )
            else:
                sandbox = await create_sandbox(
                    BaseAsyncSandbox,
                    egress_owner,
                    template=self.DEFAULT_TEMPLATE,
                    api_key=e2b_api_key,
                    timeout=timeout,
                    metadata=SandboxMetadata.for_block(
                        execution_context, "atomcode", self.id, self.DEFAULT_TEMPLATE
                    ).as_e2b(),
                )
                if pause_when_kept and not dispose_sandbox:
                    held = sandbox.sandbox_id
                    await hold_sandbox(held)

                install_result = await run_sandbox_command(
                    sandbox, ATOMCODE_INSTALL_CMD, timeout=180
                )
                if install_result.exit_code != 0:
                    raise ValueError(
                        f"Failed to install AtomCode: {install_result.stderr}"
                    )

                for cmd in setup_commands:
                    setup_result = await run_sandbox_command(sandbox, cmd)
                    if setup_result.exit_code != 0:
                        raise ValueError(
                            f"Setup command failed: {cmd}\n"
                            f"Exit code: {setup_result.exit_code}\n"
                            f"Stdout: {setup_result.stdout}\n"
                            f"Stderr: {setup_result.stderr}"
                        )

            # Set up, so worth keeping: from here a failure still reports the id.
            ready = True
            sandbox_id = sandbox.sandbox_id

            safe_working_dir = shlex.quote(working_directory)
            flags = []
            if model:
                flags.append(f"--model {shlex.quote(model)}")
            if resume_session:
                flags.append(f"--resume {shlex.quote(resume_session)}")
            extra = (" " + " ".join(flags)) if flags else ""

            atomcode_command = (
                f"cd {safe_working_dir} && "
                f"atomcode -p {self._escape_prompt(prompt)}{extra}"
            )

            timestamp_result = await run_sandbox_command(
                sandbox, "date -u -d '1 second ago' +%Y-%m-%dT%H:%M:%S"
            )
            if timestamp_result.exit_code != 0:
                raise RuntimeError(
                    f"Failed to capture timestamp: {timestamp_result.stderr}"
                )
            start_timestamp = (
                timestamp_result.stdout.strip() if timestamp_result.stdout else None
            )

            result = await run_sandbox_command(
                sandbox,
                atomcode_command,
                envs=atomcode_env,
                timeout=0,
            )
            if result.exit_code != 0:
                error_msg = result.stderr or result.stdout or "Unknown error"
                raise ValueError(
                    f"AtomCode command failed with exit code {result.exit_code}:\n"
                    f"{error_msg}"
                )

            response = (result.stdout or "").strip()

            sandbox_files = await extract_and_store_sandbox_files(
                sandbox=sandbox,
                working_directory=working_directory,
                execution_context=execution_context,
                since_timestamp=start_timestamp,
                text_only=False,
            )

            return response, sandbox_files, sandbox_id

        except Exception as e:
            raise AtomCodeExecutionError(str(e), sandbox_id) from e

        finally:
            # A box whose install or setup failed is no use to a later run, which
            # does neither on a box it is given.
            if sandbox and (dispose_sandbox or not ready):
                await kill_sandbox(sandbox)
            elif held:
                await release_sandbox(held, sandbox, api_key=e2b_api_key)

    def _escape_prompt(self, prompt: str) -> str:
        """Escape the prompt for safe shell execution."""
        escaped = prompt.replace("'", "'\"'\"'")
        return f"'{escaped}'"

    def max_usage(self, input_data: BlockInput) -> NodeExecutionStats | None:
        if input_data.get("sandbox_id"):
            return self.walltime_bound(None)
        return self.walltime_bound(input_data.get("timeout"))

    async def run(
        self,
        input_data: Input,
        *,
        e2b_credentials: APIKeyCredentials,
        atomcode_credentials: APIKeyCredentials,
        execution_context: "ExecutionContext",
        **kwargs,
    ) -> BlockOutput:
        if (
            is_system_credential(atomcode_credentials.id)
            or atomcode_credentials.is_managed
        ):
            yield "error", OWN_ATOMCODE_KEY_REQUIRED
            return
        try:
            response, files, sandbox_id = await self.execute_atomcode(
                e2b_api_key=e2b_credentials.api_key.get_secret_value(),
                atomcode_credentials=atomcode_credentials,
                prompt=input_data.prompt,
                timeout=input_data.timeout,
                setup_commands=input_data.setup_commands,
                working_directory=input_data.working_directory,
                model=input_data.model,
                base_url=input_data.base_url,
                resume_session=input_data.resume_session,
                existing_sandbox_id=input_data.sandbox_id,
                dispose_sandbox=input_data.dispose_sandbox,
                execution_context=execution_context,
                pause_when_kept=uses_platform_e2b_key(e2b_credentials),
            )

            yield "response", response
            yield "files", [f.model_dump() for f in files]
            yield "sandbox_id", sandbox_id if not input_data.dispose_sandbox else None

        except AtomCodeExecutionError as e:
            # The retained box's id is yielded before the error: the framework
            # raises as soon as it sees an "error" output, so anything after it
            # is never consumed and the caller could not recover the sandbox.
            if not input_data.dispose_sandbox and e.sandbox_id:
                yield "sandbox_id", e.sandbox_id
            user_failures = _USER_FAILURES
            if not uses_platform_e2b_key(e2b_credentials):
                user_failures += (AuthenticationException,)
            if e.__cause__ and not isinstance(e.__cause__, user_failures):
                raise e.__cause__
            yield "error", str(e)
        except ValueError as e:
            yield "error", str(e)
