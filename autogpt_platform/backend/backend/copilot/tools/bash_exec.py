"""Bash execution tool — run shell commands on E2B or in a bubblewrap sandbox.

When an E2B sandbox is available in the current execution context the command
runs directly on the remote E2B cloud environment.  This means:

- **Persistent filesystem**: files survive across turns via HTTP-based sync
  with the sandbox's ``/home/user`` directory (E2B files API), shared with
  SDK Read/Write/Edit tools.
- **Full internet access**: E2B sandboxes have unrestricted outbound network.
- **Execution isolation**: E2B provides a fresh, containerised Linux environment.

Connected accounts reach the box as environment variables (``GH_TOKEN`` and
``GITHUB_TOKEN`` for GitHub).  When the box's egress goes through the
credential swap proxy (``backend.util.e2b_network``), those variables hold a
placeholder and the proxy puts the real value in on the way out, so no stored
credential is ever in the box.  Without the proxy they hold the real token,
as they always have.

When E2B is *not* configured the tool falls back to **bubblewrap** (bwrap):
OS-level isolation with a whitelist-only filesystem, no network, and resource
limits.  Requires bubblewrap to be installed (Linux only).
"""

import asyncio
import contextlib
import logging
import shlex
from contextlib import AsyncExitStack
from functools import partial
from typing import TYPE_CHECKING, Any

from e2b import AsyncSandbox, CommandExitException
from e2b.exceptions import NotFoundException, TimeoutException
from pydantic import BaseModel

from backend.copilot.constants import HUNG_TOOL_CAP_SECONDS
from backend.copilot.context import (
    E2B_PATH,
    E2B_WORKDIR,
    get_bash_command_as_written,
    get_current_permissions,
    get_current_sandbox,
    get_workdir,
    is_local_pc_executor,
    looks_like_sdk_tool_result_path,
    sdk_tool_result_redirect_hint,
)
from backend.copilot.credential_selection import (
    CredentialSelectionUnavailable,
    selected_credentials,
)
from backend.copilot.gate.executed_files import RunFiles
from backend.copilot.gate.policy import Effect
from backend.copilot.gate.run_files import all_that_fit, read_run_files
from backend.copilot.gate.shell_write import workspace_write_target
from backend.copilot.gate.subject import Subject
from backend.copilot.integration_creds import (
    connections_kept_from_the_shell,
    expert_allowed_ids,
    get_github_user_git_identity,
    grant_scoped_github_to_box,
    grant_to_box,
    leased_integration_env_vars,
    link_github_grant_profile,
    placeholder_env,
    placeholder_grants,
)
from backend.copilot.model import ChatSession
from backend.copilot.permissions import allowed_providers
from backend.copilot.sdk.env import config as chat_config
from backend.copilot.tools.team_expert_answers import shell_note
from backend.integrations.credential_lease import (
    CredentialLease,
    run_with_credential_lease_guard,
)
from backend.util.e2b_network import box_pinned, reattach_command
from backend.util.sandbox_login import changed_login_files, read_capped, run_internal

from .base import BaseTool
from .connect_integration import requested_scopes
from .e2b_sandbox import SandboxOwner, keep_sandbox_running
from .local_pc_shim import COMMAND_TIMEOUT_SECONDS
from .models import BashExecResponse, ErrorResponse, ToolResponseBase
from .sandbox import MAX_OUTPUT_SIZE, get_workspace_dir, has_full_sandbox, run_sandboxed

if TYPE_CHECKING:
    from .local_pc_shim import LocalPCShim

logger = logging.getLogger(__name__)
MIN_BASH_TIMEOUT_SECONDS = 1
MAX_BASH_TIMEOUT_SECONDS = 25 * 60
E2B_COMMAND_STOP_TIMEOUT_SECONDS = 10


async def _stop_e2b_command(sandbox: AsyncSandbox, handle: Any | None) -> None:
    if handle is not None:
        try:
            killed = await asyncio.wait_for(
                asyncio.shield(handle.kill()),
                timeout=E2B_COMMAND_STOP_TIMEOUT_SECONDS,
            )
            if killed:
                return
        except Exception:
            logger.exception("[E2B] failed to kill command handle")
    try:
        await asyncio.wait_for(
            asyncio.shield(sandbox.kill()),
            timeout=E2B_COMMAND_STOP_TIMEOUT_SECONDS,
        )
    except Exception:
        logger.exception("[E2B] failed to kill sandbox after command cancellation")


# Headroom on the box's running-time limit past the command's own timeout, so
# the box is still up to report the result (or the timeout) and to be killed.
_SANDBOX_LIMIT_MARGIN_SECONDS = 60
# A stream that breaks this close to the command's deadline is its timeout.
# The SDK's own deadline starts after ours and is rounded to the millisecond,
# so it never fires earlier than this; any earlier break is the box's doing.
_DEADLINE_SLACK_SECONDS = 0.05
# Reattaches to a running command after its stream to the box drops.
_MAX_RECONNECTS = 3
_KILL_TIMEOUT_SECONDS = 10
# The turn's idle watchdog fires HUNG_TOOL_CAP_SECONDS after the last SDK
# message, which is before the gate, keep_sandbox_running (up to ~40s) and
# stream setup. Capping this far below it lets the tool's own timeout land first.
_HUNG_CAP_MARGIN_SECONDS = 120


class BashExecTool(BaseTool):
    """Execute Bash commands on E2B or in a bubblewrap sandbox."""

    has_gate_subject = True
    writes_files = True

    @property
    def name(self) -> str:
        return "bash_exec"

    @property
    def description(self) -> str:
        sandbox = get_current_sandbox()
        if is_local_pc_executor(sandbox):
            shell = (
                "the Windows command shell"
                if sandbox.platform.lower() == "windows"
                else "the machine's POSIX shell"
            )
            return (
                f"Execute a command with {shell} on the user's Local PC. "
                "This is explicitly enabled, full user-level command execution; "
                "the file API workspace jail does not confine shell commands. "
                f"Killed after `timeout` seconds, at most {COMMAND_TIMEOUT_SECONDS}."
            )
        return (
            "Execute a Bash command or script. Shares filesystem with SDK file tools. "
            "Useful for scripts, data processing, and package installation. "
            "Killed after `timeout` seconds. Anything that should persist belongs "
            "in ~/workspace (a durable folder; the user's uploads are not in it, "
            "see list_workspace_files); other paths are scratch. The "
            "desktop (start_desktop) is this same machine, all paths included. "
            "Expert sessions: ~/workspace is the expert's own machine, ~/shared "
            "is the user's folder."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        sandbox = get_current_sandbox()
        command_description = "Bash command or script."
        timeout_description = "Timeout in seconds; raise for long-running commands."
        if is_local_pc_executor(sandbox):
            command_description = (
                "Windows command-shell input."
                if sandbox.platform.lower() == "windows"
                else "POSIX-shell command or script."
            )
            # The companion stops every command at its own cap.
            timeout_description = (
                f"Timeout in seconds, at most {COMMAND_TIMEOUT_SECONDS}."
            )
        return {
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": command_description,
                },
                "timeout": {
                    "type": "integer",
                    "description": timeout_description,
                    "default": 120,
                    "minimum": MIN_BASH_TIMEOUT_SECONDS,
                    "maximum": MAX_BASH_TIMEOUT_SECONDS,
                    "title": "Time limit",
                    "format": "seconds",
                },
            },
            "required": ["command"],
        }

    @property
    def requires_auth(self) -> bool:
        # True because _execute_on_e2b hands the box the user's connected
        # accounts (GH_TOKEN etc.): the tokens themselves without the swap
        # proxy, placeholders the proxy turns into them with it.  Either way
        # the command acts with the user's accounts, so only an authenticated
        # user may run one.
        return True

    async def gate_subject(
        self, user_id: str, session: ChatSession, args: dict[str, Any]
    ) -> Subject | None:
        """A command that only writes one workspace file is judged as that write."""
        command = args.get("command")
        target = workspace_write_target(command) if isinstance(command, str) else None
        if target is None or not await _lands_on(target):
            return None
        return Subject(key="write_workspace_file", name=target, effect=Effect.WORKSPACE)

    async def gate_context(self, args: dict[str, Any]) -> RunFiles | None:
        """The scripts this command runs, and the login files changed since the
        sandbox was made."""
        command = args.get("command")
        sandbox = get_current_sandbox()
        # The probes below run commands on the box; on a Local PC that box is
        # the user's own machine, so they are not run there.
        if (
            not isinstance(command, str)
            or sandbox is None
            or is_local_pc_executor(sandbox)
        ):
            return None
        async with asyncio.TaskGroup() as group:
            # `bash -l` runs these before the command itself.
            login_files = group.create_task(changed_login_files(sandbox))
            reading = group.create_task(
                read_run_files(command, partial(read_capped, sandbox))
            )
        files = reading.result()
        texts = login_files.result() | files.texts
        return all_that_fit(command, files.model_copy(update={"texts": texts}))

    @property
    def is_available(self) -> bool:
        # A Local PC chat runs commands on the user's computer, which needs
        # neither E2B nor this server's sandbox; it hides bash itself when the
        # companion offers no shell.
        return (
            bool(chat_config.active_e2b_api_key)
            or has_full_sandbox()
            or is_local_pc_executor(get_current_sandbox())
        )

    async def _execute(
        self,
        user_id: str | None,
        session: ChatSession,
        command: str = "",
        timeout: int = 120,
        **kwargs: Any,
    ) -> ToolResponseBase:
        """Run a bash command on E2B (if available) or in a bubblewrap sandbox.

        Dispatches to :meth:`_execute_on_e2b` when a sandbox is present in the
        current execution context, otherwise falls back to the local bubblewrap
        sandbox.  Returns a :class:`BashExecResponse` on success or an
        :class:`ErrorResponse` when the sandbox is unavailable or the command
        is empty.
        """
        session_id = session.session_id if session else None

        command = command.strip()
        timeout = int(timeout)

        if not command:
            return ErrorResponse(
                message="No command provided.",
                error="empty_command",
                session_id=session_id,
            ).from_outside()

        if not MIN_BASH_TIMEOUT_SECONDS <= timeout <= MAX_BASH_TIMEOUT_SECONDS:
            return ErrorResponse(
                message=(
                    "Timeout must be between "
                    f"{MIN_BASH_TIMEOUT_SECONDS} and {MAX_BASH_TIMEOUT_SECONDS} seconds."
                ),
                error="invalid_timeout",
                session_id=session_id,
            )

        # Pre-flight redirect: bash sandbox can't reach host-side SDK
        # tool-result paths. Without this the model burns turns retrying
        # `cat /root/.claude/projects/...` after `Permission denied`.
        # Checks the command as written, minus its ``@@agptfile:`` refs, so
        # neither a ref nor the file content it expands to trips the check.
        # A command that is only refs is unset, and its expanded script is
        # checked instead.
        as_written = get_bash_command_as_written()
        if as_written is None:
            as_written = command
        if looks_like_sdk_tool_result_path(as_written):
            return ErrorResponse(
                message=sdk_tool_result_redirect_hint(as_written),
                error="sdk_tool_result_path_in_bash_command",
                session_id=session_id,
            ).from_outside()

        sandbox = get_current_sandbox()
        if is_local_pc_executor(sandbox):
            return await self._execute_on_local_pc(
                sandbox, command, timeout, session_id
            )
        if sandbox is not None:
            return await self._execute_on_e2b(
                sandbox,
                command,
                timeout,
                session_id,
                user_id,
                required_scopes=requested_scopes(session),
                owner=(SandboxOwner.for_chat(session) if session else None),
            )

        # Bubblewrap fallback: local isolated execution.
        if not has_full_sandbox():
            return ErrorResponse(
                message="bash_exec requires bubblewrap sandbox (Linux only).",
                error="sandbox_unavailable",
                session_id=session_id,
            ).from_outside()

        workspace = get_workspace_dir(session_id or "default")

        stdout, stderr, exit_code, timed_out = await run_sandboxed(
            command=["bash", "-c", command],
            cwd=workspace,
            timeout=timeout,
        )

        return BashExecResponse(
            message=(
                "Execution timed out"
                if timed_out
                else f"Command executed with status code {exit_code}"
            ),
            stdout=stdout,
            stderr=stderr,
            exit_code=exit_code,
            timed_out=timed_out,
            session_id=session_id,
        ).from_outside(stdout, stderr)

    async def _execute_on_local_pc(
        self,
        sandbox: "LocalPCShim",
        command: str,
        timeout: int,
        session_id: str | None,
    ) -> ToolResponseBase:
        """Run *command* on the user's Local PC through its companion.

        No connected-account tokens or git identity are handed to the user's
        machine, and no shell is assumed: ``shell="auto"`` picks the POSIX
        shell or cmd.exe, and the companion answers SHELL_NOT_AVAILABLE when
        neither exists.

        Each stream keeps at most ``MAX_OUTPUT_SIZE``, as on E2B. The command
        answers once, after it ends, so it cannot be stopped at that limit;
        the companion sends at most a bounded prefix of its output.
        """
        try:
            result = await sandbox.commands.run(
                command,
                shell="auto",
                cwd=get_workdir(sandbox),
                timeout=timeout,
                envs={},
            )
        except Exception as exc:
            logger.error("[LocalPC] bash_exec failed: %s", exc, exc_info=True)
            return ErrorResponse(
                message=f"Local PC execution failed: {exc}",
                error="local_pc_execution_error",
                session_id=session_id,
            ).from_outside(str(exc))
        stdout = result.stdout or ""
        stderr = result.stderr or ""
        return _build_completion_response(
            stdout[:MAX_OUTPUT_SIZE],
            stderr[:MAX_OUTPUT_SIZE],
            result.exit_code,
            [],
            session_id,
            timed_out=result.timed_out,
            output_truncated=(
                result.output_truncated
                or len(stdout) > MAX_OUTPUT_SIZE
                or len(stderr) > MAX_OUTPUT_SIZE
            ),
        )

    async def _execute_on_e2b(
        self,
        sandbox: AsyncSandbox,
        command: str,
        timeout: int,
        session_id: str | None,
        user_id: str | None = None,
        required_scopes: dict[str, frozenset[str]] | None = None,
        owner: SandboxOwner | None = None,
    ) -> ToolResponseBase:
        """Execute *command* on the E2B sandbox via commands.run().

        Connected accounts go into the command's env (e.g. GH_TOKEN), so CLI
        tools like ``gh`` work without manual authentication: as placeholders
        when the box egresses through the swap proxy, as the real tokens when
        it does not.
        """
        # The turn stops following a tool after the hung-tool cap and pauses
        # the box, so a longer timeout only keeps an unwatched box billing.
        timeout = min(max(timeout, 1), HUNG_TOOL_CAP_SECONDS - _HUNG_CAP_MARGIN_SECONDS)
        envs: dict[str, str] = {"PATH": E2B_PATH}
        credential_leases: list[CredentialLease] = []
        async with AsyncExitStack() as stack:
            # Injected token values, redacted from the output (see
            # _build_completion_response).  Placeholders are not secret.
            secret_values: list[str] = []
            kept: list[str] = []
            github_notice = ""
            # Whether the accounts below were prepared for a pinned box; None
            # when none were.
            prepared_pinned: bool | None = None
            if user_id is not None:
                # An expert's box gets only what the expert was granted.
                allowed_ids = await expert_allowed_ids(
                    user_id,
                    owner.id if owner is not None and owner.is_expert else None,
                )
                # The run's ceiling on connected accounts.  Without the proxy,
                # leaving a provider's token out is what keeps it from the box.
                # Behind it, a provider outside the ceiling gets no grant (and
                # so empty variables); the ceiling recorded when the box's
                # egress was pinned, enforced by the swap service, is what
                # holds.
                providers = allowed_providers(get_current_permissions())
                github_allowed = providers is None or "github" in providers
                scopes = (required_scopes or {}).get("github")
                try:
                    # A scope-based retry must not switch accounts just because
                    # the connection card's selection could not be read.
                    selected = await selected_credentials(
                        session_id,
                        require_read_for=(
                            "github" if scopes and github_allowed else None
                        ),
                    )
                except CredentialSelectionUnavailable:
                    return ErrorResponse(
                        message="The selected GitHub account is temporarily unavailable. The command did not run. Please retry.",
                        error="credential_selection_unavailable",
                        session_id=session_id,
                    )
                github_id = selected.get("github")
                github_token: str | None = None
                # What this box was pinned to at its create or reconnect,
                # never the setting or the user's flag read again: a
                # placeholder in a box that egresses directly fails at the
                # provider.
                prepared_pinned = await box_pinned(sandbox.sandbox_id)
                if prepared_pinned:
                    grants, github_id, github_notice = await _proxy_grants(
                        sandbox.sandbox_id,
                        user_id,
                        required_scopes,
                        selected,
                        providers,
                        allowed_ids,
                    )
                    envs.update(placeholder_env(grants))
                else:
                    # Each injected token stays leased while the command runs:
                    # losing access to it stops the command.
                    integration_env = await stack.enter_async_context(
                        leased_integration_env_vars(
                            user_id,
                            credential_leases,
                            required_scopes,
                            selected,
                            providers,
                            allowed_ids=allowed_ids,
                        )
                    )
                    secret_values = [v for v in integration_env.values() if v]
                    envs.update(integration_env)
                    # Behind the proxy the variables hold placeholders, so the
                    # identity lookup fetches its own token there.
                    github_token = integration_env.get(
                        "GH_TOKEN"
                    ) or integration_env.get("GITHUB_TOKEN")

                # Set git author/committer identity from the user's GitHub
                # profile so commits made in the sandbox are attributed
                # correctly; not for a run whose ceiling leaves GitHub out,
                # which may not use it.
                # Nor for a team's expert whose shell gets no key, for GitHub or
                # any other: the name would be on commits it can't push.
                kept = await connections_kept_from_the_shell(prepared_pinned)
                if github_allowed and not kept:
                    git_identity = await _github_git_identity(
                        user_id,
                        bool(scopes),
                        bool(prepared_pinned),
                        github_id,
                        github_token,
                        allowed_ids,
                    )
                    if git_identity:
                        envs.update(git_identity)

            # The box's running-time limit was armed when this turn connected;
            # E2B pauses the box at it, breaking the command's stream mid-run.
            await keep_sandbox_running(
                sandbox,
                max(
                    chat_config.e2b_sandbox_timeout,
                    timeout + _SANDBOX_LIMIT_MARGIN_SECONDS,
                ),
                owner,
            )
            # A reconnect from another turn sharing the box can pin or un-pin
            # it while this command's accounts were being prepared: checked
            # again just before it runs, so a pinned box never gets real
            # tokens and a direct one never placeholders.
            if (
                prepared_pinned is not None
                and await box_pinned(sandbox.sandbox_id) != prepared_pinned
            ):
                return ErrorResponse(
                    message=(
                        "The sandbox's connection to the credential proxy "
                        "changed while this command was being prepared, so it "
                        "did not run. Run it again."
                    ),
                    error="egress_changed",
                    session_id=session_id,
                )
            try:
                run = await run_with_credential_lease_guard(
                    _follow_command(sandbox, command, timeout, envs), credential_leases
                )
                if credential_leases and run.lost:
                    await _stop_e2b_command(sandbox, None)
            except TimeoutException as exc:
                return ErrorResponse(
                    message=(
                        "The sandbox did not confirm the command started within "
                        "the request timeout, so it may or may not have run "
                        f"({exc}). This is not the command's {timeout}s timeout."
                    ),
                    error="e2b_start_timeout",
                    session_id=session_id,
                ).from_outside()
            except Exception as exc:
                logger.error("[E2B] bash_exec failed: %s", exc, exc_info=True)
                return ErrorResponse(
                    message=f"E2B execution failed: {exc}",
                    error="e2b_execution_error",
                    session_id=session_id,
                ).from_outside(str(exc))
            response = _run_response(run, timeout, secret_values, session_id)
            if response.exit_code and kept:
                response.message = f"{response.message.rstrip('.')}. {shell_note(kept)} If the command needed it, say so plainly."
            if github_notice and response.exit_code != 0:
                response.message += (
                    f" If this command needs GitHub access: {github_notice}"
                )
            return response


class _E2BRun(BaseModel):
    """How a command on the box ended, with all the output we received."""

    stdout: str
    stderr: str
    elapsed: float
    exit_code: int | None = None
    timed_out: bool = False
    # It printed more than MAX_OUTPUT_SIZE on one stream; the rest is not kept.
    output_exceeded: bool = False
    # Kill sent after either: True done, False not found, None unknown.
    killed: bool | None = None
    # Nothing the command started is left: every process in its session or
    # under its shell was killed, or had ended.
    children_killed: bool = False
    # Why we stopped following a command that had not ended: the stream
    # error's type name.
    lost: str | None = None
    # The command ended while we were not attached: no exit code.
    ended_unseen: bool = False
    reconnects: int = 0


# Shown with a failed command whose GitHub request was held back (see
# ``_proxy_grants``).
_GITHUB_GRANT_UNAVAILABLE = (
    "GitHub access was temporarily unavailable. "
    "Check the command result before retrying."
)
_GITHUB_OTHER_ACCOUNT = (
    "This sandbox already has a different GitHub account. Ask the user to "
    "choose the GitHub account for this chat on the connection card before "
    "using GitHub."
)


async def _proxy_grants(
    sandbox_id: str,
    user_id: str,
    required_scopes: dict[str, frozenset[str]] | None,
    selected: dict[str, str],
    providers: tuple[str, ...] | None,
    allowed_ids: frozenset[str] | None,
) -> tuple[dict[str, str], str | None, str]:
    """What a box behind the swap proxy is granted for one command.

    Returns the grants (provider to credential id) the command's placeholders
    resolve for, the GitHub credential the command acts as (for its commit
    author), and a notice for the model when a scoped GitHub request was held
    back, empty otherwise.

    A GitHub scope hint (a shell setup card asked for extra scopes) can rank
    another account first, but it is not the user's choice: without an
    explicit pick in the chat it may make the box's first GitHub grant or renew
    the one it has, never add a second account beside it.
    """
    grants = await placeholder_grants(
        user_id,
        required_scopes,
        selected,
        providers,
        allowed_ids=allowed_ids,
    )
    scopes = (required_scopes or {}).get("github")
    github_id = selected.get("github")
    scoped_id = grants.pop("github", None) if scopes and not github_id else None
    try:
        # Before the command runs: its placeholders resolve only for
        # credentials granted to this box.
        await grant_to_box(sandbox_id, grants)
    except Exception:
        # The command still runs; its placeholders go out as they are and fail
        # at the provider, the safe side.
        logger.warning(
            "[E2B] Could not grant credentials to %.12s", sandbox_id, exc_info=True
        )
    notice = ""
    if scoped_id:
        granted = await grant_scoped_github_to_box(sandbox_id, scoped_id)
        if granted:
            grants["github"] = scoped_id
        elif granted is None:
            notice = _GITHUB_GRANT_UNAVAILABLE
        else:
            # An existing grant can belong to another account. Never silently
            # run a write under that identity.
            notice = _GITHUB_OTHER_ACCOUNT
    if not scopes:
        return grants, github_id, notice
    github_id = grants.get("github")
    if github_id:
        # The scoped account's author may already be cached for its token.
        link_github_grant_profile(
            user_id,
            github_id,
            scopes,
            selected.get("github"),
            allowed_ids=allowed_ids,
        )
    return grants, github_id, notice


async def _github_git_identity(
    user_id: str,
    scoped: bool,
    behind_proxy: bool,
    github_id: str | None,
    github_token: str | None,
    allowed_ids: frozenset[str] | None,
) -> dict[str, str] | None:
    """The commit author for the GitHub account the command was given.

    *github_token* is the real token injected into a box that egresses
    directly; behind the proxy there is none and *github_id* names the granted
    credential.  For a *scoped* command the author comes only from the account
    the command actually got, never a second lookup that could pick another.
    """
    if scoped and not behind_proxy:
        # The exact credential already chosen for the command.
        if not github_token:
            return None
    elif scoped and not github_id:
        # Its scoped grant was held back: the command has no GitHub account.
        return None
    return await get_github_user_git_identity(
        user_id,
        github_id,
        allowed_ids=allowed_ids,
        access_token=github_token,
    )


async def _follow_command(
    sandbox: AsyncSandbox, command: str, timeout: int, envs: dict[str, str]
) -> _E2BRun:
    """Run *command* on the box and follow it to its end or its *timeout*.

    The SDK raises ``TimeoutException`` for more than the command's own
    deadline: the box pausing or dying, or a proxy cancelling the stream,
    surface the same way at any elapsed time.  Only a break at the deadline
    is the timeout (the command is then killed); before it, the command is
    still running on the box, so the stream is reattached instead of the
    command reported as failed.  Output printed while detached is not
    replayed by E2B.  Raises only when the command could not be started.
    """
    loop = asyncio.get_running_loop()
    stdout = _CappedOutput()
    stderr = _CappedOutput()
    started = loop.time()
    deadline = started + timeout
    start_task = asyncio.create_task(
        sandbox.commands.run(
            f"exec setsid -w bash -c {shlex.quote(command)}",
            background=True,
            cwd=E2B_WORKDIR,
            timeout=timeout,
            envs=envs,
            on_stdout=stdout.append,
            on_stderr=stderr.append,
        )
    )
    try:
        handle = await asyncio.shield(start_task)
    except BaseException:
        try:
            handle = await asyncio.wait_for(
                asyncio.shield(start_task), timeout=E2B_COMMAND_STOP_TIMEOUT_SECONDS
            )
        except BaseException:
            handle = None
        await _stop_e2b_command(sandbox, handle)
        raise
    pid = handle.pid
    reconnects = 0

    def outcome(**kwargs: Any) -> _E2BRun:
        return _E2BRun(
            stdout="".join(stdout.chunks),
            stderr="".join(stderr.chunks),
            elapsed=loop.time() - started,
            reconnects=reconnects,
            **kwargs,
        )

    try:
        while True:
            try:
                result = await handle.wait()
                return outcome(exit_code=result.exit_code)
            except CommandExitException as exc:
                return outcome(exit_code=exc.exit_code)
            except Exception as exc:
                if stdout.exceeded or stderr.exceeded:
                    # The handle keeps its own copy of every chunk while followed;
                    # the kill still runs if detaching fails.
                    with contextlib.suppress(Exception):
                        await handle.disconnect()
                    return outcome(output_exceeded=True, **await _kill(sandbox, pid))
                remaining = deadline - loop.time()
                if remaining <= _DEADLINE_SLACK_SECONDS:
                    return outcome(timed_out=True, **await _kill(sandbox, pid))
                logger.warning(
                    "[E2B] bash_exec lost its stream to pid %s after %.1fs of %ds "
                    "(%s: %s)",
                    pid,
                    loop.time() - started,
                    timeout,
                    type(exc).__name__,
                    exc,
                )
                if reconnects >= _MAX_RECONNECTS:
                    return outcome(lost=type(exc).__name__)
                reconnects += 1
                try:
                    handle = await reattach_command(
                        sandbox,
                        pid,
                        timeout=remaining,
                        on_stdout=stdout.append,
                        on_stderr=stderr.append,
                    )
                except NotFoundException:
                    return outcome(ended_unseen=True)
                except Exception as reconnect_exc:
                    if deadline - loop.time() <= _DEADLINE_SLACK_SECONDS:
                        return outcome(timed_out=True, **await _kill(sandbox, pid))
                    logger.warning(
                        "[E2B] bash_exec could not reattach to pid %s: %s",
                        pid,
                        reconnect_exc,
                    )
                    return outcome(lost=type(exc).__name__)

    except BaseException:
        stopped = await _kill(sandbox, pid)
        if stopped.get("killed") is not True or not stopped.get("children_killed"):
            await _stop_e2b_command(sandbox, None)
        raise


class _CappedOutput:
    """One output stream of a command, kept up to ``MAX_OUTPUT_SIZE``."""

    def __init__(self) -> None:
        self.chunks: list[str] = []
        self.exceeded = False
        self._room = MAX_OUTPUT_SIZE

    def append(self, chunk: str) -> None:
        # Raising stops the SDK reading the stream, and handle.wait() re-raises it.
        kept = chunk[: self._room]
        self.chunks.append(kept)
        self._room -= len(kept)
        if len(kept) < len(chunk):
            self.exceeded = True
            raise _OutputExceeded


class _OutputExceeded(Exception):
    """A command printed more than ``MAX_OUTPUT_SIZE`` on one stream."""


async def _kill(sandbox: AsyncSandbox, pid: int) -> dict[str, Any]:
    children_killed = await _kill_children(sandbox, pid)
    try:
        killed = await asyncio.wait_for(
            sandbox.commands.kill(pid), timeout=_KILL_TIMEOUT_SECONDS
        )
    except Exception as exc:
        logger.warning(f"[E2B] Could not kill pid {pid}: {exc}")
        killed = None
    return {"killed": killed, "children_killed": children_killed}


async def _kill_children(sandbox: AsyncSandbox, pid: int) -> bool:
    try:
        result = await run_internal(
            sandbox,
            _KILL_TREE_SCRIPT.replace("__PID__", str(pid)),
            timeout=_KILL_TIMEOUT_SECONDS,
        )
    except Exception as exc:
        logger.warning("[E2B] Could not kill the children of pid %s: %s", pid, exc)
        return False
    return result.exit_code == 0


# envd's kill reaches only the shell it started, and at a timeout envd has
# already killed and reaped that shell itself, leaving what it started (`npm
# install && npm run build`) running under new parents. Those are found by the
# session the command runs in (`_follow_command`) as well as under the shell.
# This stops the shell if it is still there, so it cannot start the next step
# once a child dies, then stops and kills the rest. The shell itself is left for
# envd's kill. Exits non-zero if any of them is still alive afterwards (e.g. one
# run as root).
# /proc is read through cat because awk aborts on an input file that vanished
# after the glob expanded, which any process exiting meanwhile causes, and the
# listing would then come back empty. A child can fork between a listing and
# its STOP, so the stopping repeats until the listing holds still; if it never
# does, whatever forked after the last listing may survive, so that exits 1 too.
_KILL_TREE_SCRIPT = r"""
p=__PID__
kill -STOP "$p" 2>/dev/null
under() {
  cat /proc/[0-9]*/stat 2>/dev/null | awk -v root="$p" '
    { pid = $1; s = $0; sub(/.*\) /, "", s); split(s, f, " ")
      parent[pid] = f[2]; state[pid] = f[1]
      if (f[4] == root && pid != root) { mine[pid] = 1; q[++n] = pid } }
    END { q[++n] = root
          while (n) { r = q[n--]
                      for (k in parent) if (parent[k] == r && !(k in mine)) {
                        mine[k] = 1; q[++n] = k } }
          for (k in mine) if (state[k] != "Z") print k }
  ' | sort -n
}
kids= settled=
for _ in 1 2 3 4 5 6 7 8 9 10; do
  now=$(under); [ "$now" = "$kids" ] && settled=1 && break
  kids=$now; [ -n "$kids" ] && kill -STOP $kids 2>/dev/null
done
[ -n "$kids" ] && kill -KILL $kids 2>/dev/null
[ -n "$settled" ] || exit 1
for _ in 1 2 3 4 5 6 7 8 9 10; do
  [ -z "$(under)" ] && exit 0
  sleep 0.1
done
exit 1
"""


def _run_response(
    run: _E2BRun, timeout: int, secret_values: list[str], session_id: str | None
) -> BashExecResponse:
    if run.exit_code is not None:
        response = _build_completion_response(
            run.stdout, run.stderr, run.exit_code, secret_values, session_id
        )
        # envd reports Go's ExitCode(), which is -1 for a process a signal ended.
        if run.exit_code == -1:
            response.message = _SHELL_KILLED_MESSAGE
        if run.reconnects:
            response.message += (
                f" (the connection to the sandbox dropped {run.reconnects} "
                "time(s) and was resumed; output printed meanwhile may be "
                "missing)"
            )
        return response

    elapsed = f"{run.elapsed:.1f}s"
    if run.timed_out or run.output_exceeded:
        # killed is False at a timeout: envd kills and reaps the shell at its
        # own deadline, before ours lands.
        if run.killed is None:
            fate = "it could not be killed and may still be running."
        elif run.children_killed:
            fate = "it was killed, with every process it started."
        else:
            fate = (
                "the shell was killed, but processes it started may still be running."
            )
        if run.timed_out:
            note = f"Timed out after {timeout}s"
        else:
            note = (
                f"Printed more than {MAX_OUTPUT_SIZE:,} characters; redirect "
                "output to a file and read parts of it"
            )
        message = f"{note}; {fate}"
    elif run.ended_unseen:
        note = (
            f"Lost the connection to the sandbox after {elapsed} (timeout "
            f"{timeout}s); the command ended meanwhile, exit code unknown"
        )
        message = (
            f"{note}. Any output it printed after the drop is lost; it was "
            "not killed and did not time out."
        )
    else:
        note = (
            f"Lost the connection to the sandbox after {elapsed} (timeout "
            f"{timeout}s); the command may still be running"
        )
        message = (
            f"{note}. It did not time out and was not killed (the stream "
            f"to it broke: {run.lost}). "
            "Check whether it is still running (e.g. with ps) before running "
            "it again."
        )
    response = _build_completion_response(
        run.stdout, run.stderr, -1, secret_values, session_id
    )
    # First line of stderr, so it is what the chat shows for this call.
    response.stderr = f"{note}\n{response.stderr}".rstrip("\n")
    response.message = message
    response.timed_out = run.timed_out
    return response


def _build_completion_response(
    stdout: str | None,
    stderr: str | None,
    exit_code: int,
    secret_values: list[str],
    session_id: str | None,
    *,
    timed_out: bool = False,
    output_truncated: bool = False,
) -> BashExecResponse:
    """The command's result, with any injected token replaced by [REDACTED].

    Not a security control: a literal match on one command's output, beaten by
    base64, ``rev`` or a newline, blind to files read back and to anything sent
    over the network.  It only keeps an accidental ``env`` from printing a
    token into the chat.  Behind the swap proxy there is no token in the box
    and nothing to redact.
    """
    out = stdout or ""
    err = stderr or ""
    for secret in secret_values:
        out = out.replace(secret, "[REDACTED]")
        err = err.replace(secret, "[REDACTED]")
    return BashExecResponse(
        message=(
            "Execution timed out and output was truncated by the Local PC executor limit."
            if timed_out and output_truncated
            else (
                "Execution timed out"
                if timed_out
                else (
                    f"Command executed with status code {exit_code}. Output was truncated "
                    "by the Local PC executor limit."
                    if output_truncated
                    else f"Command executed with status code {exit_code}"
                )
            )
        ),
        stdout=out,
        stderr=err,
        exit_code=exit_code,
        timed_out=timed_out,
        output_truncated=output_truncated,
        session_id=session_id,
    ).from_outside(out, err)


# `bash -c '<command>'` carries the whole command in its own argv, which is
# what a `pkill -f` pattern taken from that command then matches.
_SHELL_KILLED_MESSAGE = (
    "The command's shell was killed by a signal before it finished, so later "
    "steps in the command did not run. The signal can come from a `pkill -f` "
    "whose pattern matches this command's own text, from running out of "
    "memory, or from another process. If the command runs `pkill -f`, use "
    "`pkill -x <name>` instead, or `pkill -f '[p]attern'` if the command does "
    "not also contain `pattern`."
)


async def _lands_on(path: str) -> bool:
    """A shell write to ``path`` lands there: no symlink on it, and no changed login
    file, which runs first and can redirect it (``CDPATH``, an exported ``cat``).
    Same accepted race as ``_check_sandbox_symlink_escape``."""
    sandbox = get_current_sandbox()
    if sandbox is None or is_local_pc_executor(sandbox):
        return False
    try:
        if await changed_login_files(sandbox):
            return False
        result = await run_internal(
            sandbox, f"readlink -m -- {shlex.quote(path)}", cwd=E2B_WORKDIR, timeout=5
        )
    except Exception:
        logger.warning("Could not resolve a bash_exec write target", exc_info=True)
        return False
    return result.exit_code == 0 and (result.stdout or "").strip() == path
