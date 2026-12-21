import asyncio
import logging
import time
import uuid
from collections.abc import AsyncIterable
from dataclasses import replace

from luxor_ai import AsyncClient, AsyncSandbox, CommandResult
from pydantic import BaseModel

from backend.sdk import (
    APIKeyCredentials,
    Block,
    BlockCategory,
    BlockEffect,
    BlockOutput,
    BlockSchemaInput,
    BlockSchemaOutput,
    CredentialsMetaInput,
    SchemaField,
)
from backend.util.sandbox_output import MAX_SANDBOX_OUTPUT_SIZE

from ._config import TEST_CREDENTIALS, TEST_CREDENTIALS_INPUT, create_client, luxor

logger = logging.getLogger(__name__)
SANDBOX_CLEANUP_MARGIN_SECONDS = 60
CLEANUP_TIMEOUT_SECONDS = 30
COMMAND_GRACE_SECONDS = 30
SANDBOX_NAME_SUFFIX_LENGTH = 12
TIMEOUT_OUTPUT_TAIL_CHARS = 1000


class CommandNotCompletedError(Exception):
    """The command timed out or never started, so there is no result to emit."""


def _timeout_message(timeout_seconds: int, result: CommandResult) -> str:
    message = f"Command timed out after {timeout_seconds} seconds"
    for stream, text in (
        ("stdout", result.stdout_text),
        ("stderr", result.stderr_text),
    ):
        if text.strip():
            tail = text[-TIMEOUT_OUTPUT_TAIL_CHARS:]
            message += f"\n{stream} before the timeout:\n{tail}"
    return message


class SandboxExecution(BaseModel):
    sandbox_id: str
    stdout: str
    stderr: str
    exit_code: int
    duration_seconds: float
    startup_time_seconds: float


class LuxorRunCodeBlock(Block):
    class Input(BlockSchemaInput):
        credentials: CredentialsMetaInput = luxor.credentials_field(
            description="Luxor API key from https://luxor.ai"
        )
        command: str = SchemaField(
            description="Shell command to run in a fresh Luxor sandbox",
            placeholder="python3 -c \"print('hello from Luxor')\"",
            min_length=1,
        )
        working_directory: str = SchemaField(
            description="Working directory (defaults to the sandbox home directory)",
            default="",
            advanced=True,
        )
        environment: dict[str, str] = SchemaField(
            description=(
                "Environment variables passed only to the command; avoid values the "
                "command may print"
            ),
            default_factory=dict,
            advanced=True,
        )
        timeout_seconds: int = SchemaField(
            description="Maximum command runtime in seconds",
            default=120,
            ge=1,
            le=900,
            advanced=True,
        )
        startup_timeout_seconds: int = SchemaField(
            description="Maximum time to wait for the sandbox to become ready",
            default=180,
            ge=30,
            le=300,
            advanced=True,
        )

    class Output(BlockSchemaOutput):
        stdout: str = SchemaField(description="Command standard output")
        stderr: str = SchemaField(description="Command standard error")
        exit_code: int = SchemaField(description="Command exit code")
        duration_seconds: float = SchemaField(
            description="Command execution time in seconds"
        )
        startup_time_seconds: float = SchemaField(
            description="Sandbox create-to-ready time in seconds"
        )
        sandbox_id: str = SchemaField(description="ID of the ephemeral sandbox")

    def __init__(self):
        super().__init__(
            id="327a0cac-3947-4d90-a32c-66509bf156c4",
            description=(
                "Run a shell command in a fresh Luxor cloud sandbox. If cleanup fails, "
                "the sandbox expires at its lifetime limit."
            ),
            categories={BlockCategory.DEVELOPER_TOOLS},
            effect=BlockEffect.EXTERNAL,
            input_schema=self.Input,
            output_schema=self.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={
                "credentials": TEST_CREDENTIALS_INPUT,
                "command": "printf 'hello from Luxor'",
            },
            test_output=[
                ("stdout", "hello from Luxor"),
                ("stderr", ""),
                ("exit_code", 0),
                ("duration_seconds", 0.1),
                ("startup_time_seconds", 1.0),
                ("sandbox_id", "sandbox-id"),
            ],
            test_mock={
                "execute_in_sandbox": lambda *args, **kwargs: SandboxExecution(
                    sandbox_id="sandbox-id",
                    stdout="hello from Luxor",
                    stderr="",
                    exit_code=0,
                    duration_seconds=0.1,
                    startup_time_seconds=1.0,
                )
            },
        )

    async def run(
        self, input_data: Input, *, credentials: APIKeyCredentials, **kwargs
    ) -> BlockOutput:
        try:
            result = await self.execute_in_sandbox(input_data, credentials)
        except CommandNotCompletedError as error:
            yield "error", str(error)
            return
        except Exception as error:
            yield "error", f"Luxor sandbox execution failed: {error}"
            return

        yield "stdout", result.stdout
        yield "stderr", result.stderr
        yield "exit_code", result.exit_code
        yield "duration_seconds", result.duration_seconds
        yield "startup_time_seconds", result.startup_time_seconds
        yield "sandbox_id", result.sandbox_id

    async def execute_in_sandbox(
        self, input_data: Input, credentials: APIKeyCredentials
    ) -> SandboxExecution:
        client = create_client(credentials)
        sandbox: AsyncSandbox | None = None
        try:
            started_at = time.monotonic()
            sandbox = await client.create(
                name=(f"autogpt-{uuid.uuid4().hex[:SANDBOX_NAME_SUFFIX_LENGTH]}"),
                wait=False,
                allow_inbound=False,
                disable_storage_defaults=True,
                disable_tailnet=True,
                max_duration=(
                    input_data.startup_timeout_seconds
                    + input_data.timeout_seconds
                    + SANDBOX_CLEANUP_MARGIN_SECONDS
                ),
                metadata={"integration": "autogpt"},
                tags=["autogpt", "ephemeral"],
            )
            await sandbox.wait_ready(timeout=input_data.startup_timeout_seconds)
            startup_seconds = time.monotonic() - started_at
            result = await self._run_command(sandbox, input_data)
            if result.timed_out:
                raise CommandNotCompletedError(
                    _timeout_message(input_data.timeout_seconds, result)
                )
            if result.exit_code < 0 and not result.signal:
                raise CommandNotCompletedError(
                    f"Command could not start: {result.reason or 'no reason given'}"
                )
            return SandboxExecution(
                sandbox_id=sandbox.id,
                stdout=result.stdout_text,
                stderr=result.stderr_text,
                exit_code=result.exit_code,
                duration_seconds=(result.duration_ms or 0) / 1000,
                startup_time_seconds=startup_seconds,
            )
        finally:
            await self._cleanup(client, sandbox)

    @staticmethod
    async def _run_command(sandbox: AsyncSandbox, input_data: Input) -> CommandResult:
        stdout, stderr = bytearray(), bytearray()

        async def drain(stream: AsyncIterable[bytes], output: bytearray) -> None:
            async for chunk in stream:
                if len(stdout) + len(stderr) + len(chunk) > MAX_SANDBOX_OUTPUT_SIZE:
                    raise CommandNotCompletedError(
                        f"Sandbox output exceeds the limit of {MAX_SANDBOX_OUTPUT_SIZE // 2**20} MiB"
                    )
                output.extend(chunk)

        process = await sandbox.start(
            "bash",
            "-lc",
            input_data.command,
            cwd=input_data.working_directory or None,
            env=input_data.environment,
            timeout=input_data.timeout_seconds,
            stream_only=True,
        )
        deadline = asyncio.timeout(input_data.timeout_seconds + COMMAND_GRACE_SECONDS)
        try:
            async with deadline:
                await process.close_stdin()
                await asyncio.gather(
                    drain(process.stdout, stdout), drain(process.stderr, stderr)
                )
                result = await process.wait()
        except BaseException:
            # Unblock the SDK pump even when an output queue is full.
            await process.stdout.cancel()
            await process.stderr.cancel()
            await process.kill()
            if deadline.expired():
                raise CommandNotCompletedError(
                    "Timed out waiting for Luxor command output"
                ) from None
            raise
        return replace(result, stdout=bytes(stdout), stderr=bytes(stderr))

    @staticmethod
    async def _cleanup(client: AsyncClient, sandbox: AsyncSandbox | None) -> None:
        """Best-effort teardown; must not mask the run's result or exception."""

        async def close_resources() -> None:
            try:
                if sandbox is not None:
                    async with asyncio.timeout(CLEANUP_TIMEOUT_SECONDS):
                        await sandbox.close_if_open()
            except Exception:
                sandbox_id = sandbox.id if sandbox else ""
                logger.warning(
                    f"Failed to close Luxor sandbox {sandbox_id}", exc_info=True
                )
            finally:
                try:
                    async with asyncio.timeout(CLEANUP_TIMEOUT_SECONDS):
                        await client.close()
                except Exception:
                    logger.warning("Failed to close Luxor client", exc_info=True)

        cleanup_task = asyncio.create_task(close_resources())
        try:
            await asyncio.shield(cleanup_task)
        except asyncio.CancelledError:
            await cleanup_task
            raise
