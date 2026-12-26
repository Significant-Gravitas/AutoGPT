import logging
import os
import random
import shlex
import string
import subprocess
from pathlib import Path
from typing import Iterator, Literal, Optional

import docker
from docker.errors import DockerException, ImageNotFound, NotFound
from docker.models.containers import Container as DockerContainer
from pydantic import BaseModel, Field

from forge.agent.components import ConfigurableComponent
from forge.agent.protocols import CommandProvider
from forge.command import Command, command
from forge.file_storage import FileStorage
from forge.models.json_schema import JSONSchema
from forge.utils.exceptions import (
    CodeTimeoutError,
    CommandExecutionError,
    InvalidArgumentError,
    OperationNotAllowedError,
)

logger = logging.getLogger(__name__)


def we_are_running_in_a_docker_container() -> bool:
    """Check if we are running in a Docker container

    Returns:
        bool: True if we are running in a Docker container, False otherwise
    """
    return os.path.exists("/.dockerenv")


def is_docker_available() -> bool:
    """Check if Docker is available and supports Linux containers

    Returns:
        bool: True if Docker is available and supports Linux containers, False otherwise
    """
    try:
        client = docker.from_env()
        docker_info = client.info()
        return docker_info["OSType"] == "linux"
    except Exception:
        return False


class CodeExecutionError(CommandExecutionError):
    """The operation (an attempt to run arbitrary code) returned an error"""


class CodeExecutorConfiguration(BaseModel):
    execute_local_commands: bool = False
    """Enable shell command execution"""
    shell_command_control: Literal["allowlist", "denylist"] = "allowlist"
    """Controls which list is used"""
    shell_allowlist: list[str] = Field(default_factory=list)
    """List of allowed shell commands"""
    shell_denylist: list[str] = Field(default_factory=list)
    """List of prohibited shell commands"""
    docker_container_name: str = "agent_sandbox"
    """Name of the Docker container used for code execution"""


class CodeExecutorComponent(
    CommandProvider, ConfigurableComponent[CodeExecutorConfiguration]
):
    """Provides commands to execute Python code and shell commands."""

    config_class = CodeExecutorConfiguration

    def __init__(
        self,
        workspace: FileStorage,
        config: Optional[CodeExecutorConfiguration] = None,
    ):
        ConfigurableComponent.__init__(self, config)
        self.workspace = workspace

        # Change container name if it's empty or default to prevent different agents
        # from using the same container
        default_container_name = self.config.model_fields[
            "docker_container_name"
        ].default
        if (
            not self.config.docker_container_name
            or self.config.docker_container_name == default_container_name
        ):
            random_suffix = "".join(random.choices(string.ascii_lowercase, k=8))
            self.config.docker_container_name = (
                f"{default_container_name}_{random_suffix}"
            )

        if not we_are_running_in_a_docker_container() and not is_docker_available():
            logger.info(
                "Docker is not available or does not support Linux containers. "
                "The code execution commands will not be available."
            )

        if not self.config.execute_local_commands:
            logger.info(
                "Local shell commands are disabled. To enable them,"
                " set EXECUTE_LOCAL_COMMANDS to 'True' in your config file."
            )

    def get_commands(self) -> Iterator[Command]:
        if we_are_running_in_a_docker_container() or is_docker_available():
            yield self.execute_python_code
            yield self.execute_python_file

        if self.config.execute_local_commands:
            yield self.execute_shell
            yield self.execute_shell_popen

    @command(
        ["execute_python_code"],
        "Executes the given Python code inside a single-use Docker container"
        " with access to your workspace folder",
        {
            "code": JSONSchema(
                type=JSONSchema.Type.STRING,
                description="The Python code to run",
                required=True,
            ),
            "timeout": JSONSchema(
                type=JSONSchema.Type.INTEGER,
                description="Timeout in seconds (1-600, default: 120)",
                minimum=1,
                maximum=600,
                required=False,
            ),
            "env_vars": JSONSchema(
                type=JSONSchema.Type.OBJECT,
                description="Environment variables to set for the execution",
                required=False,
            ),
        },
    )
    async def execute_python_code(
        self,
        code: str,
        timeout: int = 120,
        env_vars: dict[str, str] | None = None,
    ) -> str:
        """
        Create and execute a Python file in a Docker container
        and return the STDOUT of the executed code.

        If the code generates any data that needs to be captured,
        use a print statement.

        Args:
            code (str): The Python code to run.
            timeout (int): Timeout in seconds (default: 120).
            env_vars (dict): Environment variables to set.

        Returns:
            str: The STDOUT captured from the code when it ran.
        """

        temp_path = ""
        while True:
            temp_path = f"temp{self._generate_random_string()}.py"
            if not self.workspace.exists(temp_path):
                break
        await self.workspace.write_file(temp_path, code)

        try:
            return self.execute_python_file(
                temp_path, timeout=timeout, env_vars=env_vars
            )
        except Exception as e:
            raise CommandExecutionError(*e.args)
        finally:
            self.workspace.delete_file(temp_path)

    @command(
        ["execute_python_file"],
        "Execute an existing Python file inside a single-use Docker container"
        " with access to your workspace folder",
        {
            "filename": JSONSchema(
                type=JSONSchema.Type.STRING,
                description="The name of the file to execute",
                required=True,
            ),
            "args": JSONSchema(
                type=JSONSchema.Type.ARRAY,
                description="The (command line) arguments to pass to the script",
                required=False,
                items=JSONSchema(type=JSONSchema.Type.STRING),
            ),
            "timeout": JSONSchema(
                type=JSONSchema.Type.INTEGER,
                description="Timeout in seconds (1-600, default: 120)",
                minimum=1,
                maximum=600,
                required=False,
            ),
            "env_vars": JSONSchema(
                type=JSONSchema.Type.OBJECT,
                description="Environment variables to set for the execution",
                required=False,
            ),
        },
    )
    def execute_python_file(
        self,
        filename: str | Path,
        args: list[str] | None = None,
        timeout: int = 120,
        env_vars: dict[str, str] | None = None,
    ) -> str:
        """Execute a Python file in a Docker container and return the output

        Args:
            filename (Path): The name of the file to execute
            args (list, optional): The arguments with which to run the python script
            timeout (int): Timeout in seconds (default: 120)
            env_vars (dict): Environment variables to set

        Returns:
            str: The output of the file
        """
        if args is None:
            args = []
        logger.info(f"Executing python file '{filename}'")

        if not str(filename).endswith(".py"):
            raise InvalidArgumentError("Invalid file type. Only .py files are allowed.")

        file_path = self.workspace.get_path(filename)
        if not self.workspace.exists(file_path):
            # Mimic the response that you get from the command line to make it
            # intuitively understandable for the LLM
            raise FileNotFoundError(
                f"python: can't open file '{filename}': "
                f"[Errno 2] No such file or directory"
            )

        # Prepare environment variables
        exec_env = os.environ.copy()
        if env_vars:
            exec_env.update(env_vars)

        if we_are_running_in_a_docker_container():
            logger.debug(
                "App is running in a Docker container; "
                f"executing {file_path} directly..."
            )
            with self.workspace.mount() as local_path:
                try:
                    result = subprocess.run(
                        [
                            "python",
                            "-B",
                            str(file_path.relative_to(self.workspace.root)),
                        ]
                        + args,
                        capture_output=True,
                        encoding="utf8",
                        cwd=str(local_path),
                        timeout=timeout,
                        env=exec_env,
                    )
                except subprocess.TimeoutExpired:
                    raise CodeTimeoutError(
                        f"Python execution timed out after {timeout} seconds"
                    )
                if result.returncode == 0:
                    return result.stdout
                else:
                    output = "\n".join(filter(None, [result.stdout, result.stderr]))
                    raise CodeExecutionError(
                        self._describe_failure(output, result.returncode)
                    )

        logger.debug("App is not running in a Docker container")
        return self._run_python_code_in_docker(file_path, args, timeout, env_vars)

    @staticmethod
    def _describe_failure(output: str, exit_code: int) -> str:
        """Say why a script failed. The end of its output usually has the reason."""
        return output[-10_000:].strip() or f"EXIT CODE: {exit_code}"

    @staticmethod
    def _command_name_variants(command_token: str) -> set[str]:
        """Return the spellings of an executable that a name list should match.

        The program that actually runs is determined by the OS from the first
        token of ``shlex.split(command_line)``. A denylist of bare command names
        (e.g. ``rm``) must therefore be compared against both the raw first
        token and its basename, so that a path- or ``./``-qualified spelling of
        the same program (``/bin/rm``, ``/usr/bin/rm``, ``./rm``) cannot slip
        past the filter. Returns the raw token and its basename.
        """
        variants = {command_token, os.path.basename(command_token)}
        variants.discard("")
        return variants

    def validate_command(self, command_line: str) -> tuple[bool, bool]:
        """Check whether a command is allowed and whether it may be executed in a shell.

        If shell command control is enabled, we disallow executing in a shell, because
        otherwise the model could circumvent the command filter using shell features.

        Args:
            command_line (str): The command line to validate
            config (Config): The app config including shell command control settings

        Returns:
            bool: True if the command is allowed, False otherwise
            bool: True if the command may be executed in a shell, False otherwise
        """
        if not command_line:
            return False, False

        try:
            tokens = shlex.split(command_line)
        except ValueError as e:
            raise InvalidArgumentError(f"Could not parse the command line: {e}")
        if not tokens:
            return False, False

        command_name = tokens[0]

        if self.config.shell_command_control == "allowlist":
            # Allowlist stays a strict, fail-closed exact match on the invoked
            # token: an operator must list exactly what they permit.
            return command_name in self.config.shell_allowlist, False
        elif self.config.shell_command_control == "denylist":
            # Match the denylist against both the raw first token and its
            # basename, so a path-prefixed / "./"-qualified spelling of a denied
            # program (e.g. "/bin/rm" vs "rm") cannot bypass the denylist.
            command_names = self._command_name_variants(command_name)
            denied = bool(command_names & set(self.config.shell_denylist))
            return not denied, False
        else:
            return True, True

    @command(
        ["execute_shell"],
        "Execute a Shell Command, non-interactive commands only",
        {
            "command_line": JSONSchema(
                type=JSONSchema.Type.STRING,
                description="The command line to execute",
                required=True,
            ),
            "timeout": JSONSchema(
                type=JSONSchema.Type.INTEGER,
                description="Timeout in seconds (1-600, default: 120)",
                minimum=1,
                maximum=600,
                required=False,
            ),
            "working_dir": JSONSchema(
                type=JSONSchema.Type.STRING,
                description="Working directory (default: workspace root)",
                required=False,
            ),
        },
    )
    def execute_shell(
        self,
        command_line: str,
        timeout: int = 120,
        working_dir: str | None = None,
    ) -> str:
        """Execute a shell command and return the output

        Args:
            command_line (str): The command line to execute
            timeout (int): Timeout in seconds (default: 120)
            working_dir (str): Working directory for command execution

        Returns:
            str: The output of the command
        """
        allow_execute, allow_shell = self.validate_command(command_line)
        if not allow_execute:
            logger.info(f"Command '{command_line}' not allowed")
            raise OperationNotAllowedError("This shell command is not allowed.")

        # Determine working directory
        if working_dir:
            exec_dir = self.workspace.get_path(working_dir)
            if not exec_dir.exists():
                raise InvalidArgumentError(
                    f"Working directory '{working_dir}' does not exist."
                )
        else:
            exec_dir = self.workspace.root

        logger.info(
            f"Executing command '{command_line}' in working directory '{exec_dir}'"
        )

        try:
            result = subprocess.run(
                command_line if allow_shell else shlex.split(command_line),
                capture_output=True,
                shell=allow_shell,
                cwd=str(exec_dir),
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            raise CodeTimeoutError(f"Shell command timed out after {timeout} seconds")

        output = f"STDOUT:\n{result.stdout.decode()}\nSTDERR:\n{result.stderr.decode()}"
        if result.returncode != 0:
            output += f"\nEXIT CODE: {result.returncode}"
        return output

    @command(
        ["execute_shell_popen"],
        "Execute a Shell Command, non-interactive commands only",
        {
            "command_line": JSONSchema(
                type=JSONSchema.Type.STRING,
                description="The command line to execute",
                required=True,
            )
        },
    )
    def execute_shell_popen(self, command_line: str) -> str:
        """Execute a shell command with Popen and returns an english description
        of the event and the process id

        Args:
            command_line (str): The command line to execute

        Returns:
            str: Description of the fact that the process started and its id
        """
        allow_execute, allow_shell = self.validate_command(command_line)
        if not allow_execute:
            logger.info(f"Command '{command_line}' not allowed")
            raise OperationNotAllowedError("This shell command is not allowed.")

        cwd = self.workspace.root

        logger.info(f"Executing command '{command_line}' in working directory '{cwd}'")

        do_not_show_output = subprocess.DEVNULL
        process = subprocess.Popen(
            command_line if allow_shell else shlex.split(command_line),
            shell=allow_shell,
            stdout=do_not_show_output,
            stderr=do_not_show_output,
            cwd=cwd,
        )

        return f"Subprocess started with PID:'{str(process.pid)}'"

    def _run_python_code_in_docker(
        self,
        filename: str | Path,
        args: list[str],
        timeout: int = 120,
        env_vars: dict[str, str] | None = None,
    ) -> str:
        """Run a Python script in a Docker container

        Args:
            filename: Path to the Python file
            args: Command line arguments for the script
            timeout: Timeout in seconds
            env_vars: Environment variables to set

        Returns:
            str: The output of the script
        """
        file_path = self.workspace.get_path(filename)
        try:
            client = docker.from_env()
            image_name = "python:3-alpine"
            container_is_fresh = False
            container_name = self.config.docker_container_name
            with self.workspace.mount() as local_path:
                try:
                    container: DockerContainer = client.containers.get(
                        container_name
                    )  # type: ignore
                    # Remove existing container - it may have stale mounts from
                    # a previous run with a different workspace directory
                    logger.debug(
                        f"Removing existing container '{container_name}' "
                        "to refresh mount bindings"
                    )
                    container.remove(force=True)
                    raise NotFound("Container removed, recreating")
                except NotFound:
                    try:
                        client.images.get(image_name)
                        logger.debug(f"Image '{image_name}' found locally")
                    except ImageNotFound:
                        logger.info(
                            f"Image '{image_name}' not found locally,"
                            " pulling from Docker Hub..."
                        )
                        # Use the low-level API to stream the pull response
                        low_level_client = docker.APIClient()
                        for line in low_level_client.pull(
                            image_name, stream=True, decode=True
                        ):
                            # Print the status and progress, if available
                            status = line.get("status")
                            progress = line.get("progress")
                            if status and progress:
                                logger.info(f"{status}: {progress}")
                            elif status:
                                logger.info(status)

                    # Use timeout for container sleep duration
                    sleep_duration = str(max(timeout, 60))
                    logger.debug(f"Creating new {image_name} container...")
                    container: DockerContainer = client.containers.run(
                        image_name,
                        ["sleep", sleep_duration],
                        volumes={
                            str(local_path.resolve()): {
                                "bind": "/workspace",
                                "mode": "rw",
                            }
                        },
                        working_dir="/workspace",
                        stderr=True,
                        stdout=True,
                        detach=True,
                        name=container_name,
                        environment=env_vars or {},
                    )  # type: ignore
                    container_is_fresh = True

                if not container.status == "running":
                    container.start()
                elif not container_is_fresh:
                    container.restart()

                logger.debug(f"Running {file_path} in container {container.name}...")

                # Prepare environment for exec_run
                exec_env = env_vars or {}

                exec_result = container.exec_run(
                    [
                        "python",
                        "-B",
                        file_path.relative_to(self.workspace.root).as_posix(),
                    ]
                    + args,
                    stderr=True,
                    stdout=True,
                    environment=exec_env,
                )

                if exec_result.exit_code != 0:
                    raise CodeExecutionError(
                        self._describe_failure(
                            exec_result.output.decode("utf-8"), exec_result.exit_code
                        )
                    )

                return exec_result.output.decode("utf-8")

        except DockerException as e:
            logger.warning(
                "Could not run the script in a container. "
                "If you haven't already, please install Docker: "
                "https://docs.docker.com/get-docker/"
            )
            raise CommandExecutionError(f"Could not run the script in a container: {e}")

    def _generate_random_string(self, length: int = 8):
        # Create a string of all letters and digits
        characters = string.ascii_letters + string.digits
        # Use random.choices to generate a random string
        random_string = "".join(random.choices(characters, k=length))
        return random_string
