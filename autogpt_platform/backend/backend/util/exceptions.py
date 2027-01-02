import re
from enum import Enum
from typing import Literal, Mapping


class BlockError(Exception):
    """An error occurred during the running of a block.

    Exposes the underlying message as ``str(exc)`` without a framing prefix
    so ``yield "error", str(exc)`` surfaces the actual cause to the user.
    The block name and id are kept as attributes for structured logging.
    """

    def __init__(self, message: str, block_name: str, block_id: str) -> None:
        super().__init__(message)
        self.block_name = block_name
        self.block_id = block_id


class BlockInputError(BlockError, ValueError):
    """The block had incorrect inputs, resulting in an error condition"""


class BlockOutputError(BlockError, ValueError):
    """The block had incorrect outputs, resulting in an error condition"""


class BlockExecutionError(BlockError, ValueError):
    """The block failed to execute at runtime, resulting in a handled error"""

    def __init__(self, message: str | None, block_name: str, block_id: str) -> None:
        if message is None:
            message = "Output error was None"
        super().__init__(message, block_name, block_id)


class BlockUnknownError(BlockError):
    """Critical unknown error with block handling"""

    def __init__(self, message: str | None, block_name: str, block_id: str) -> None:
        if not message:
            message = "Unknown error occurred"
        super().__init__(message, block_name, block_id)


class MissingConfigError(Exception):
    """The attempted operation requires configuration which is not available"""


class CredentialsExpiredError(ValueError):
    """A stored API key is past its ``expires_at``. A ``ValueError``, so the
    executor counts it as the user's to fix, like a credential that is gone."""


class NotFoundError(ValueError):
    """The requested record was not found, resulting in an error condition"""


class ExpertNotFoundError(NotFoundError):
    def __init__(self, expert_id: str):
        super().__init__(expert_id)
        self.expert_id = expert_id

    def __str__(self) -> str:
        return f"Expert {self.expert_id} not found"


class ExpertWriteNotReadableError(Exception):
    """A write landed, but the expert could not be read back afterwards.

    Deliberately not an ``ExpertNotFoundError``: the row vanishing *after* a
    committed update is the opposite of the update being refused, and callers
    must never fold the two together and report a landed change as "nothing
    was changed".
    """

    def __init__(self, expert_id: str):
        super().__init__(expert_id)
        self.expert_id = expert_id

    def __str__(self) -> str:
        return f"Expert {self.expert_id} was updated but could not be read back"


class ExpertPrivateTenancyNotFoundError(MissingConfigError):
    def __init__(self, expert_id: str):
        super().__init__(expert_id)
        self.expert_id = expert_id

    def __str__(self) -> str:
        return f"Private tenancy for expert {self.expert_id} not found"


class ExpertTemplateNotFoundError(Exception):
    """The roster template a hire referred to no longer exists."""

    def __init__(self, template_id: str):
        # args mirrors __init__ so the RPC layer can reconstruct the
        # exception; __str__ keeps the user-facing rendering.
        super().__init__(template_id)
        self.template_id = template_id

    def __str__(self) -> str:
        return f"Expert template {self.template_id} not found"


class ExpertHireUnavailableError(Exception):
    """The expert workspace could not be provisioned for a hire."""

    def __init__(self, expert_id: str):
        super().__init__(expert_id)
        self.expert_id = expert_id

    def __str__(self) -> str:
        return f"Expert {self.expert_id} could not be made available"


class ExpertLimitExceededError(Exception):
    """The account is already at its active-expert cap."""

    def __init__(self, limit: int):
        super().__init__(limit)
        self.limit = limit

    def __str__(self) -> str:
        return f"Active expert limit of {self.limit} reached"


class RaisedExpertLifetimeLimitExceededError(Exception):
    """The account has raised its lifetime maximum of experts."""

    def __init__(self, limit: int):
        super().__init__(limit)
        self.limit = limit

    def __str__(self) -> str:
        return f"Raised expert lifetime limit of {self.limit} reached"


class RoutineNotFoundError(NotFoundError):
    """No such routine on this owner."""


class RoutineChangingError(Exception):
    """A change to the routine kept finding it rewritten underneath; trying
    again finishes it."""


class RoutineTimePassedError(ValueError):
    """The single time given for the routine, or the one it has, has passed."""

    def __init__(
        self, message: str = "That time has already passed. Give a future one."
    ) -> None:
        super().__init__(message)


class RoutineUnansweredAsksError(ValueError):
    """The routine still has questions nobody answered.

    A seeded proposal names what it needs to know — which repo, which inbox,
    what hour. Scheduling it before those are answered would run it against
    guesses on somebody's account, every day, unattended.
    """


class RoutineUnreadableLimitsError(ValueError):
    """The tool limits saved on the routine no longer parse.

    Running it with no limits is what saving them prevents, and switching it on
    again only reads the same value, so the way out is a new routine.
    """


class GraphNotFoundError(NotFoundError):
    """The requested Agent Graph was not found, resulting in an error condition"""


class SubGraphsTooLargeError(ValueError):
    """A workflow's sub-workflows are more than one read may load."""


class GraphInUseError(Exception):
    """The graph can't be permanently deleted because other users, or a store
    listing, still reference it."""


class NeedConfirmation(Exception):
    """The user must explicitly confirm that they want to proceed"""


class NotAuthorizedError(ValueError):
    """The user is not authorized to perform the requested operation"""


class UserBannedError(NotAuthorizedError):
    """The owner's account is banned. Raised where new work would start for it;
    background callers skip the run."""


class GraphNotAccessibleError(NotAuthorizedError):
    """Raised when attempting to execute a graph that is not accessible to the user."""


class ScheduleCreatorAccessRevoked(NotAuthorizedError):
    """The scheduler refused a new schedule because its creator may no longer
    run workflows where it is made (`scheduler._require_creator_may_run_it`).
    Its message is written for the person who asked for the schedule; other
    refusals while scheduling are not, so callers tell this one apart."""


class GraphNotInLibraryError(GraphNotAccessibleError):
    """Raised when attempting to execute a graph that is not / no longer in the user's library."""


class PreconditionFailed(Exception):
    """The user must do something else first before trying the current operation"""


class InsufficientBalanceError(ValueError):
    user_id: str
    message: str
    balance: float
    amount: float

    def __init__(self, message: str, user_id: str, balance: float, amount: float):
        super().__init__(message)
        self.args = (message, user_id, balance, amount)
        self.message = message
        self.user_id = user_id
        self.balance = balance
        self.amount = amount

    def __str__(self):
        """Used to display the error message in the frontend, because we str() the error when sending the execution update"""
        return self.message


class TopUpActivationUnconfirmedError(Exception):
    """A top-up's payment went through, but whether its credits were made
    active could not be confirmed: the database stayed out of reach for every
    try (`backend.data.credit`), and a try whose connection was lost may have
    made them active all the same. The message names the payment and the
    transaction, for whoever settles them. Never sent again: a call that
    raised it has already been given every try it gets."""


class UserPaywalledError(Exception):
    """User has no entitlement to run a paywalled feature (NO_TIER tier
    + ``ENABLE_PLATFORM_PAYMENT`` on).

    Raised by ``add_graph_execution`` and other deep enqueue paths so
    that *every* execution entry point (HTTP route, scheduled cron,
    webhook trigger, external API, internal copilot tool) gets the same
    gate without each one having to remember a route-level dependency.
    Routes wrap this into HTTP 402; background tasks log and abandon
    the run.

    The message is for the person refused and may name someone, so logs
    record *reason* (a ``PaywallReason``) and *org_id* instead. Neither
    crosses an RPC boundary, where only the message is rebuilt.
    """

    def __init__(
        self,
        message: str = "A subscription is required to run this feature.",
        *,
        reason: str | None = None,
        org_id: str | None = None,
    ) -> None:
        super().__init__(message)
        self.reason = reason
        self.org_id = org_id


class OrgAccessRefusedError(UserPaywalledError):
    """Refused in an organization the person isn't an active member of, one
    that has been deleted, or one that is archived: not allowed there, rather
    than asked to pay.

    A :class:`UserPaywalledError`, so background work abandons it as it does
    any refusal; routes answer 403 rather than 402. A handler for both catches
    this one first, or it goes down the payment path.
    """


class ExecutionFailureReason(str, Enum):
    """Structured reasons for terminal graph execution failures."""

    INSUFFICIENT_BALANCE = "insufficient_balance"
    ENTITLEMENT_REQUIRED = "entitlement_required"


# Keep this legacy-only fallback synchronized with the equivalent predicates in
# autogpt_platform/analytics/queries/graph_execution.sql and the shared corpus in
# exceptions_test.py. Live failures are classified by type, never by these messages.
_LEGACY_INSUFFICIENT_BALANCE_PATTERNS = (
    re.compile(r"You have no credits left to run an agent\."),
    re.compile(
        r"Insufficient balance of \$-?\d+(?:\.\d+)?, "
        r"where this will cost \$-?\d+(?:\.\d+)?"
    ),
    re.compile(
        r"Insufficient balance to run [A-Za-z_][A-Za-z0-9_]*: "
        r"dynamic-cost blocks require a positive balance\."
    ),
    re.compile(r"Organization has -?\d+ credits but needs \d+"),
)


def get_execution_failure_reason(
    error: BaseException | str | None,
    *,
    allow_legacy_text: bool = False,
) -> ExecutionFailureReason | None:
    """Classify trusted exceptions, with an opt-in fallback for persisted text."""
    if isinstance(error, InsufficientBalanceError):
        return ExecutionFailureReason.INSUFFICIENT_BALANCE
    if isinstance(error, UserPaywalledError):
        return ExecutionFailureReason.ENTITLEMENT_REQUIRED
    if (
        allow_legacy_text
        and isinstance(error, str)
        and any(
            pattern.fullmatch(error)
            for pattern in _LEGACY_INSUFFICIENT_BALANCE_PATTERNS
        )
    ):
        return ExecutionFailureReason.INSUFFICIENT_BALANCE
    return None


class ModerationError(ValueError):
    """Content moderation failure during execution"""

    user_id: str
    message: str
    graph_exec_id: str
    moderation_type: str
    content_id: str | None

    def __init__(
        self,
        message: str,
        user_id: str,
        graph_exec_id: str,
        moderation_type: str = "content",
        content_id: str | None = None,
    ):
        super().__init__(message)
        self.args = (message, user_id, graph_exec_id, moderation_type, content_id)
        self.message = message
        self.user_id = user_id
        self.graph_exec_id = graph_exec_id
        self.moderation_type = moderation_type
        self.content_id = content_id

    def __str__(self):
        """Used to display the error message in the frontend, because we str() the error when sending the execution update"""
        if self.content_id:
            return f"{self.message} (Moderation ID: {self.content_id})"
        return self.message


class GraphValidationError(ValueError):
    """Structured validation error for graph validation failures.

    ``credentials_lookup_failed`` marks one raised when the owner's credentials
    couldn't be read at all, because the store or the call to it failed. No
    key is then known to be unusable, so a scheduled run fails that attempt
    instead of telling its owner one is. Over RPC only the message and
    ``node_errors`` are rebuilt, so it reads False there; the scheduler, which
    validates in its own process, is what reads it."""

    def __init__(
        self,
        message: str,
        node_errors: Mapping[str, Mapping[str, str]] | None = None,
        *,
        credentials_lookup_failed: bool = False,
    ):
        super().__init__(message)
        self.message = message
        self.node_errors = node_errors or {}
        self.credentials_lookup_failed = credentials_lookup_failed

    def __str__(self):
        return self.message + "".join(
            [
                f"\n  {node_id}:"
                + "".join([f"\n    {k}: {e}" for k, e in errors.items()])
                for node_id, errors in self.node_errors.items()
            ]
        )


class BlockDisabledError(ValueError):
    """A workflow uses a block that is switched off, so it can't run.

    Subclasses ``ValueError``, so a handler that catches ``ValueError`` catches
    it too. Over RPC only the message is rebuilt, so ``block_id`` is then None.
    """

    def __init__(self, message: str, block_id: str | None = None):
        super().__init__(message)
        self.block_id = block_id


class GraphActivationError(ValueError):
    """A graph cannot be activated, e.g. a required credential is missing,
    revoked, or its OAuth token can no longer be refreshed.

    Its message is written for the user; the API layer answers it with a 400.
    """


class InvalidInputError(ValueError):
    """Raised when user input validation fails (e.g., search term too long)"""

    pass


class DatabaseError(Exception):
    """Raised when there is an error interacting with the database"""

    pass


class UnreadableIntegrationsError(Exception):
    """A person's integrations record is there but can't be decrypted or validated.
    It must be left as it is: it may be readable again under the right key."""


class RedisError(Exception):
    """Raised when there is an error interacting with Redis"""

    pass


class LinkAlreadyExistsError(ValueError):
    """A platform_linking target (server or user) is already linked."""


class LinkTokenExpiredError(ValueError):
    """A platform_linking token has expired or been consumed."""


class LinkFlowMismatchError(ValueError):
    """A platform_linking token was used for the wrong flow (server vs user)."""


class PlatformLinkUnconfirmedError(NotFoundError):
    """A check that a chat platform link is still its owner's got no answer,
    so the work for the link didn't go ahead. No sign the link is gone:
    trying again may work. A `NotFoundError`, so a caller that turns that
    into a failed start does so for this too."""


class DuplicateChatMessageError(ValueError):
    """The same user message is already in flight for this chat session."""


class SharedCredentialsRefusedError(ValueError):
    """A block was asked to run on a platform-owned key it may not use."""


class WebhookRegistrationError(Exception):
    """Registering a webhook with an external service failed."""


class WebhookSetupUnavailableError(Exception):
    """Webhook setup infrastructure (e.g. the Redis setup lock) is
    temporarily unavailable. Retryable server-side condition — not a
    configuration problem, so don't map it to a 4xx."""


class SchedulerUnavailableError(Exception):
    """The scheduler refused the connection or didn't answer a read in time.

    It restarts on every deploy, so this is transient (HTTP 503): nothing was
    read or changed, and asking again shortly is safe. A retrying RPC client
    passes it on at once: the read has already waited out its bound, and
    retrying would multiply that wait. ``outage_seconds`` is how long this
    process's schedule reads had been failing when it was raised."""

    def __init__(self, message: str, outage_seconds: float = 0.0):
        # args carries both, so the RPC layer can rebuild it from them.
        super().__init__(message, outage_seconds)
        self.message = message
        self.outage_seconds = outage_seconds

    def __str__(self):
        return self.message


class RequestSlotUnavailableError(Exception):
    """Every request-transaction slot in this process stayed taken for the
    whole wait (`backend.data.request_slots`). Nothing was read or changed, so
    asking again shortly is safe (HTTP 503)."""


ORGANIZATION_BUSY_MESSAGE = (
    "This organization is busy right now. Try again in a moment."
)


class OrganizationBusyError(Exception):
    """A membership, role, team or organization change waited out its bound
    for the locks it takes (`backend.data.tenancy.CHANGE_LOCK_TIMEOUT`):
    writes in the organization were holding them. Nothing was changed, its
    transaction is rolled back, so asking again shortly is safe (HTTP 503).
    Its message is written for the person who made the change."""

    def __init__(self, message: str = ORGANIZATION_BUSY_MESSAGE):
        super().__init__(message)


REMOVAL_UNFINISHED_MESSAGE = (
    "This removal didn't finish. Contact support to restore the membership."
)


class RemovalUnfinishedError(Exception):
    """A member's removal failed after their part was cleared, and their
    membership couldn't be given back while the organization stayed busy:
    it is left suspended (`backend.api.features.orgs.member_removal`). A
    removal starts only from an active membership, so asking again can't
    finish it; support can give the membership back (HTTP 500). Its message
    is written for the person who made the change."""

    def __init__(self, message: str = REMOVAL_UNFINISHED_MESSAGE):
        super().__init__(message)


class ScopeLocksBusyError(DatabaseError):
    """A call outside a request waited too long for a lock its check needs
    (`backend.data.tenancy.OUTSIDE_REQUEST_LOCK_TIMEOUT`): a membership,
    role, team or workflow change was holding it. The call stops at that lock,
    before the work it guards, and its transaction is rolled back, so asking
    again shortly is safe (HTTP 503; the RPC clients retry it).

    *lock* names the kind of lock it waited for, as the busy answer is
    counted (`backend.util.rpc_metrics.BUSY_ANSWERS`): a scope's, a
    workflow's, or "work" for one the write's own statements took. It is set
    where the error is raised, and doesn't cross the RPC."""

    lock: str = "unknown"


NEW_CHAT_UNAVAILABLE_MESSAGE = (
    "Your chat couldn't be started just now. Try again in a moment."
)


class NewChatUnavailableError(DatabaseError):
    """A chat wasn't created because Redis, which holds what waits for a chat's
    next turn, failed or didn't answer in time. The create is rolled back, so
    asking again is safe (HTTP 503). Its message is written for the person."""

    def __init__(self, message: str = NEW_CHAT_UNAVAILABLE_MESSAGE):
        super().__init__(message)


class ExpertRunPausedError(ValueError):
    """An expert-attributed run (schedule, trigger, or ``run_agent`` from her
    chat) was refused because the expert's schedules are paused (weekly credit
    budget reached or archive)."""

    def __init__(self, message: str, expert_id: str):
        super().__init__(message)
        # args carries both values so the RPC layer can reconstruct the
        # exception; __str__ keeps user-facing rendering to the message.
        self.args = (message, expert_id)
        self.message = message
        self.expert_id = expert_id

    def __str__(self):
        return self.message


class CodedError(Exception):
    """A refusal with a stable `code`, which the answer carries beside the sentence.
    Combined with the error that decides its status. For what is refused below the API,
    in the data layer or behind a service; a route that refuses by itself raises
    `CodedHTTPException` (`backend.api.utils.exceptions`)."""

    def __init__(self, message: str, code: str) -> None:
        super().__init__(message)
        # Both, as a caller in another service rebuilds the error from its args: one
        # made of it takes them too, whatever else it says by itself.
        self.args = (message, code)
        self.message = message
        self.code = code

    def __str__(self) -> str:
        return self.message


class ConflictError(Exception):
    """The request conflicts with the resource's current state (HTTP 409): a name
    already taken, or a lost race with a concurrent change, which a retry may win."""


class RoutineChangedError(CodedError, ConflictError):
    """The routine isn't any more what the caller agreed to, or wrote their change on.
    Nothing was done."""

    # The one that `TeamExpertRoutineRefusal`, its answer, knows.
    code: Literal["routine_changed"]

    def __init__(
        self,
        message: str = "Somebody has changed this routine meanwhile. Look at it again "
        "first.",
        code: Literal["routine_changed"] = "routine_changed",
    ) -> None:
        super().__init__(message, code)


class ApprovalsOffError(CodedError, ConflictError):
    """Nobody may become responsible for a routine of a team's expert while approvals
    aren't on for them, as none of its runs would start. Nothing was done."""

    def __init__(self, message: str, code: str = "approvals_off") -> None:
        super().__init__(message, code)


class ApprovalsUnreadError(CodedError, OrganizationBusyError):
    """Whether approvals are on for somebody couldn't be read, so they can't become
    responsible for a routine of a team's expert now. Nothing was done, and trying again
    may work."""

    def __init__(self, message: str, code: str = "approvals_unread") -> None:
        super().__init__(message, code)


class PrivateConflictError(ConflictError):
    """A `ConflictError` whose message names a person or their organization:
    shown to the caller, never logged."""


class ScheduleLimitError(ValueError):
    """The account already holds the most schedules it may (HTTP 400), so a
    new one is refused until one is deleted."""


class EmailUndeliverableError(ValueError):
    """The mail provider won't deliver to this address (an earlier hard bounce,
    spam complaint or suppression), so retrying the send can't succeed."""
