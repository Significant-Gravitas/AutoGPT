"""Metadata stamped on every E2B sandbox the platform creates.

E2B sandbox metadata is the one record that outlives Redis keys and process
restarts, and it is what ``SandboxQuery(metadata=...)`` filters on.  Every
creation site builds its metadata here, so a box seen in the E2B dashboard,
or by a reaper, can be traced to the user, the session / expert / graph run,
the block and the deployment that made it.

Keys are prefixed ``autogpt_`` and values are always strings (E2B's
``dict[str, str]`` contract).  ``owner`` + ``kind`` are the identity CoPilot
looks boxes up by; everything else is provenance.

Several products share one E2B team, each with its own metadata schema.  The
one key they have in common is ``service``: a box is only parsed as ours when
``service == "autogpt-platform"`` (see ``SandboxMetadata.parse``), so another
product's keys are never misread and it can ignore ours the same way.
"""

from typing import TYPE_CHECKING, Literal, Mapping, Optional

from pydantic import BaseModel, ConfigDict, ValidationError

from backend.integrations.credential_scope import acting_team_expert_id
from backend.util.settings import Config

if TYPE_CHECKING:
    from backend.data.execution import ExecutionContext

METADATA_PREFIX = "autogpt_"
SERVICE_FIELD = "service"
SERVICE = "autogpt-platform"

SandboxSource = Literal["copilot", "block"]
SandboxUse = Literal["shell", "desktop", "code", "claude_code", "atomcode"]
MountState = Literal["attached", "none"]


class SandboxMetadata(BaseModel):
    """Typed view of the ``autogpt_*`` keys; ``as_e2b()`` flattens it for the SDK."""

    model_config = ConfigDict(frozen=True)

    owner: str
    kind: SandboxUse
    source: SandboxSource
    env: str
    user: Optional[str] = None
    session: Optional[str] = None
    expert: Optional[str] = None
    # Set where the expert is one a team owns, to its id.
    teams_expert: Optional[str] = None
    graph: Optional[str] = None
    graph_exec: Optional[str] = None
    node_exec: Optional[str] = None
    block: Optional[str] = None
    template: Optional[str] = None
    mounts: Optional[MountState] = None

    @classmethod
    def for_copilot(
        cls,
        owner: str,
        kind: SandboxUse,
        *,
        user_id: Optional[str] = None,
        session_id: Optional[str] = None,
        expert_id: Optional[str] = None,
        teams_expert: Optional[str] = None,
        template: Optional[str] = None,
        mounts: Optional[MountState] = None,
    ) -> "SandboxMetadata":
        """Metadata for a CoPilot box; *owner* is ``"<kind>:<id>"`` from ``SandboxOwner``."""
        return cls(
            owner=owner,
            kind=kind,
            source="copilot",
            env=deployment_env(),
            user=user_id,
            session=session_id,
            expert=expert_id,
            teams_expert=teams_expert,
            template=template,
            mounts=mounts,
        )

    @classmethod
    def for_block(
        cls,
        context: "ExecutionContext | None",
        kind: SandboxUse,
        block_id: str,
        template: Optional[str] = None,
    ) -> "SandboxMetadata":
        """Metadata for a box a graph block creates, traced to its node execution."""
        if context is None:
            return cls(
                owner=f"block:{block_id}",
                kind=kind,
                source="block",
                env=deployment_env(),
                block=block_id,
                template=template or None,
            )
        return cls(
            owner=_block_owner(context, block_id),
            kind=kind,
            source="block",
            env=deployment_env(),
            user=context.user_id,
            session=context.session_id,
            expert=context.expert_id,
            teams_expert=acting_team_expert_id(),
            graph=context.graph_id,
            graph_exec=context.graph_exec_id,
            node_exec=context.node_exec_id,
            block=block_id,
            template=template or None,
        )

    @classmethod
    def parse(cls, metadata: Mapping[str, str]) -> Optional["SandboxMetadata"]:
        """Read a box's metadata back; ``None`` unless the box is this service's.

        Unknown ``autogpt_*`` keys (from a newer or older build) are ignored;
        a box missing the identity keys is treated as not ours.
        """
        if metadata.get(SERVICE_FIELD) != SERVICE:
            return None
        fields = {
            key.removeprefix(METADATA_PREFIX): value
            for key, value in metadata.items()
            if key.startswith(METADATA_PREFIX)
            and key.removeprefix(METADATA_PREFIX) in cls.model_fields
        }
        try:
            return cls.model_validate(fields)
        except ValidationError:
            return None

    def as_e2b(self) -> dict[str, str]:
        """Flatten to E2B's ``dict[str, str]``: unset fields dropped, keys prefixed."""
        return {SERVICE_FIELD: SERVICE} | {
            f"{METADATA_PREFIX}{key}": value
            for key, value in self.model_dump(exclude_none=True).items()
        }


def owned_by_user(
    metadata: Mapping[str, str],
    user_id: Optional[str],
    kind: Optional[SandboxUse] = None,
    *,
    teams_expert: Optional[str] = None,
) -> bool:
    """Whether a box's metadata says it was created for *user_id*, and, given
    *kind*, for that use.

    Used before attaching to a sandbox id a caller supplied.  Under the
    platform's E2B key every sandbox id connects, so the stamped user is the
    only thing that makes "reconnect" mean "reconnect to your own box".  A
    box with no parseable metadata is not ours, or predates stamping, and is
    refused either way.  *kind* keeps a reconnect to the boxes its own block
    makes: a box made for another use holds what that use put in it.
    *teams_expert* is the expert a team owns that is at work for the user, if
    one is. It goes back to boxes made for it and to none of the user's own, nor
    does the user go back to its.
    """
    parsed = SandboxMetadata.parse(metadata)
    return (
        bool(user_id)
        and parsed is not None
        and parsed.user == user_id
        and (kind is None or parsed.kind == kind)
        and parsed.teams_expert == teams_expert
    )


def deployment_env() -> str:
    """The ``APP_ENV`` this process runs as (``local`` / ``dev`` / ``prod``)."""
    return Config().app_env.value


def _block_owner(context: "ExecutionContext", block_id: str) -> str:
    if context.graph_exec_id:
        return f"graph_exec:{context.graph_exec_id}"
    if context.user_id:
        return f"user:{context.user_id}"
    return f"block:{block_id}"
