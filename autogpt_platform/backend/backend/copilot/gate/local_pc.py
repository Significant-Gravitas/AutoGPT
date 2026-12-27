"""A command that runs on the person's own computer (Local PC) and not in the sandbox.

What it changes there is the person's own. So the gate tells the two places apart: a rule
that the person sets on commands holds in one of them, the card says which
(``shell_subject`` in ``sdk/computer_use_approval``), and the tuned judge is told
(``arms/local_pc``).
"""

from pydantic import BaseModel, ConfigDict

from backend.copilot.context import (
    get_current_sandbox,
    get_workdir,
    is_local_pc_executor,
)

from .policy import is_shell


class LocalPC(BaseModel):
    model_config = ConfigDict(frozen=True)

    # ``windows``, ``darwin``, ``linux`` or ``wsl2``.
    system: str
    # Where the command starts.
    folder: str


def runs_on_local_pc(tool_name: str) -> LocalPC | None:
    """The person's own computer, for a command that runs there. None for one in the
    sandbox, and for any other tool."""
    sandbox = get_current_sandbox()
    if not is_shell(tool_name) or not is_local_pc_executor(sandbox):
        return None
    return LocalPC(system=sandbox.platform, folder=get_workdir(sandbox))
