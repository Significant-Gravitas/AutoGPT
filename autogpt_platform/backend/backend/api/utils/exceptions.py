"""
Shared exception handlers for FastAPI applications.

Provides a single `add_exception_handlers` function that registers a consistent
set of exception-to-HTTP-status mappings on any FastAPI app instance. This
ensures that all mounted sub-apps (v1, v2, main) handle errors uniformly.
"""

import json
import logging
from typing import Sequence

import fastapi
import fastapi.responses
import pydantic
from fastapi.exceptions import RequestValidationError
from prisma.errors import PrismaError
from prisma.errors import RecordNotFoundError as PrismaRecordNotFoundError
from starlette import status

from backend.api.features.library.exceptions import (
    FolderAlreadyExistsError,
    FolderValidationError,
)
from backend.api.utils.validation_errors import (
    bounded_validation_errors,
    loggable_validation_errors,
)
from backend.copilot.graphiti.forget_marker import ForgetNoteError
from backend.copilot.rate_limit import UserPaywalledError
from backend.integrations.webhooks.graph_lifecycle_hooks import GraphActivationError
from backend.util.clients import SCHEDULER_SUSTAINED_OUTAGE_SECONDS
from backend.util.exceptions import (
    CodedError,
    ConflictError,
    MissingConfigError,
    NewChatUnavailableError,
    NotAuthorizedError,
    NotFoundError,
    OrgAccessRefusedError,
    OrganizationBusyError,
    PreconditionFailed,
    PrivateConflictError,
    RemovalUnfinishedError,
    RequestSlotUnavailableError,
    SchedulerUnavailableError,
)
from backend.util.service import UnhealthyServiceError
from backend.util.url_redaction import redact_url

logger = logging.getLogger(__name__)

# A deploy leaves no scheduler for about 1-2.5 min; a retry this soon is cheap
# and lands shortly after it is back.
SCHEDULER_RETRY_AFTER_SECONDS = 15
SCHEDULER_UNAVAILABLE_DETAIL = (
    "Schedules are temporarily unavailable. Try again in a moment."
)
# A request refused a slot has already waited out
# request_slots.LIVE_REQUEST_SLOT_WAIT_SECONDS on a process that is busy.
REQUEST_SLOT_RETRY_AFTER_SECONDS = 5
REQUEST_SLOT_UNAVAILABLE_DETAIL = "The server is busy. Try again in a moment."


class CodedHTTPException(fastapi.HTTPException):
    """A refusal whose body has a stable `code` beside its `detail`: the sentence
    is for a person to read, the code for a page to tell refusals apart by. For the
    API's own code; what the data layer refuses is a `CodedError`
    (`backend.util.exceptions`), as it knows no HTTP."""

    def __init__(
        self,
        status_code: int,
        *,
        detail: str,
        code: str,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(status_code, detail=detail, headers=headers)
        self.code = code


def add_exception_handlers(
    app: fastapi.FastAPI,
    *,
    server_error_detail: bool = True,
    expose_missing_config_detail: bool | None = None,
) -> None:
    """
    Register standard exception handlers on the given FastAPI app.

    Mounted sub-apps do NOT inherit exception handlers from the parent app,
    so each app instance must register its own handlers.

    ``server_error_detail=False`` keeps the exception text out of 5xx bodies:
    it can name internal services, queries and file paths. 4xx bodies still say
    what was wrong. A ``MissingConfigError`` (503) follows
    ``server_error_detail`` unless ``expose_missing_config_detail`` says
    otherwise. Its messages are written to be read (a setting a self-hoster
    hasn't filled in, or "Your expert workspace is still being set up"), so the
    REST app shows them; the external APIs keep them hidden.
    """

    if expose_missing_config_detail is None:
        expose_missing_config_detail = server_error_detail

    def _handle_error(
        status_code: int = 500,
        log_error: bool = True,
        expose_detail: bool | None = None,
    ):
        detail = server_error_detail if expose_detail is None else expose_detail
        return _error_handler(status_code, log_error, detail)

    for exception, handler in {
        # It's the client's problem: HTTP 4XX
        NotFoundError: _handle_error(status.HTTP_404_NOT_FOUND),
        NotAuthorizedError: _handle_error(status.HTTP_403_FORBIDDEN),
        # UserPaywalledError raised at deep enqueue paths (e.g. add_graph_execution)
        # maps to HTTP 402. log_error=False because it's not an error from the
        # server's perspective — the user just lacks entitlement.
        UserPaywalledError: _handle_error(
            status.HTTP_402_PAYMENT_REQUIRED, log_error=False
        ),
        # Refused because the person may not act in the organization at all
        # (no longer a member, or the organization isn't active): not allowed,
        # rather than asked to pay.
        OrgAccessRefusedError: _handle_error(
            status.HTTP_403_FORBIDDEN, log_error=False
        ),
        PreconditionFailed: _handle_error(status.HTTP_428_PRECONDITION_REQUIRED),
        RequestValidationError: _handle_validation_error,
        pydantic.ValidationError: _handle_validation_error,
        PrismaRecordNotFoundError: _handle_error(status.HTTP_404_NOT_FOUND),
        FolderAlreadyExistsError: _handle_error(status.HTTP_409_CONFLICT),
        ConflictError: _handle_error(status.HTTP_409_CONFLICT),
        PrivateConflictError: _handle_error(status.HTTP_409_CONFLICT, log_error=False),
        FolderValidationError: _handle_error(status.HTTP_400_BAD_REQUEST),
        # Bad/revoked node credentials during graph activation are the
        # client's problem, not an opaque 500.
        GraphActivationError: _handle_error(status.HTTP_400_BAD_REQUEST),
        ValueError: _handle_error(status.HTTP_400_BAD_REQUEST),
        # It's the backend's problem: HTTP 5XX
        # A health check's failure, which logs itself when raised.
        UnhealthyServiceError: _handle_error(
            status.HTTP_503_SERVICE_UNAVAILABLE, log_error=False
        ),
        # An erase that could not record itself for the chats changed nothing.
        ForgetNoteError: _handle_error(status.HTTP_503_SERVICE_UNAVAILABLE),
        MissingConfigError: _handle_error(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            expose_detail=expose_missing_config_detail,
        ),
        # Written for the person who made the change, so shown on every API.
        OrganizationBusyError: _handle_error(
            status.HTTP_503_SERVICE_UNAVAILABLE, log_error=False, expose_detail=True
        ),
        # The same, for the person who started the chat.
        NewChatUnavailableError: _handle_error(
            status.HTTP_503_SERVICE_UNAVAILABLE, log_error=False, expose_detail=True
        ),
        # The same; the removal logs it where it is raised.
        RemovalUnfinishedError: _handle_error(
            status.HTTP_500_INTERNAL_SERVER_ERROR, log_error=False, expose_detail=True
        ),
        CodedHTTPException: _handle_coded_refusal,
        SchedulerUnavailableError: _handle_scheduler_unavailable,
        RequestSlotUnavailableError: _handle_request_slot_unavailable,
        PrismaError: _handle_error(status.HTTP_500_INTERNAL_SERVER_ERROR),
        Exception: _handle_error(status.HTTP_500_INTERNAL_SERVER_ERROR),
    }.items():
        app.add_exception_handler(exception, handler)


def _error_handler(status_code: int, log_error: bool, server_error_detail: bool):
    def handler(request: fastapi.Request, exc: Exception):
        if log_error:
            if status_code >= 500:
                logger.exception(
                    "%s %s failed. Investigate and resolve the underlying issue: %s",
                    request.method,
                    redact_url(request.url.path),
                    exc,
                    exc_info=exc,
                )
            else:
                logger.warning(
                    "%s %s failed with %d: %s",
                    request.method,
                    redact_url(request.url.path),
                    status_code,
                    exc,
                )

        hint = (
            "Adjust the request and retry."
            if status_code < 500
            else "Check server logs and dependent services."
        )
        return fastapi.responses.JSONResponse(
            content={
                "message": f"Failed to process {request.method} {request.url.path}",
                "detail": (
                    str(exc)
                    if status_code < 500 or server_error_detail
                    else "Internal server error"
                ),
                "hint": hint,
                **({"code": exc.code} if isinstance(exc, CodedError) else {}),
            },
            status_code=status_code,
        )

    return handler


def _handle_coded_refusal(
    request: fastapi.Request, exc: Exception
) -> fastapi.responses.Response:
    assert isinstance(exc, CodedHTTPException)
    return fastapi.responses.JSONResponse(
        content={"detail": exc.detail, "code": exc.code},
        status_code=exc.status_code,
        headers=exc.headers,
    )


def _handle_scheduler_unavailable(
    request: fastapi.Request, exc: Exception
) -> fastapi.responses.Response:
    assert isinstance(exc, SchedulerUnavailableError)
    # A deploy's gap is expected, so a warning, which Sentry doesn't file. An
    # outage longer than any deploy is an error, which it does. The length
    # comes with the exception: this sync handler runs in a worker thread.
    logger.log(
        (
            logging.ERROR
            if exc.outage_seconds >= SCHEDULER_SUSTAINED_OUTAGE_SECONDS
            else logging.WARNING
        ),
        "%s %s answered 503; the scheduler has been out for %.0fs: %s",
        request.method,
        redact_url(request.url.path),
        exc.outage_seconds,
        exc,
    )
    return fastapi.responses.JSONResponse(
        content={
            "message": f"Failed to process {request.method} {request.url.path}",
            "detail": SCHEDULER_UNAVAILABLE_DETAIL,
            "hint": f"Retry in {SCHEDULER_RETRY_AFTER_SECONDS} seconds.",
        },
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        headers={"Retry-After": str(SCHEDULER_RETRY_AFTER_SECONDS)},
    )


def _handle_request_slot_unavailable(
    request: fastapi.Request, exc: Exception
) -> fastapi.responses.Response:
    # A warning, which Sentry doesn't file: the wait metric
    # (autogpt_live_request_slot_wait_seconds) is what shows a process that
    # keeps refusing.
    logger.warning(
        "%s %s answered 503: %s",
        request.method,
        redact_url(request.url.path),
        exc,
    )
    return fastapi.responses.JSONResponse(
        content={
            "message": f"Failed to process {request.method} {request.url.path}",
            "detail": REQUEST_SLOT_UNAVAILABLE_DETAIL,
            "hint": f"Retry in {REQUEST_SLOT_RETRY_AFTER_SECONDS} seconds.",
        },
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        headers={"Retry-After": str(REQUEST_SLOT_RETRY_AFTER_SECONDS)},
    )


async def _handle_validation_error(
    request: fastapi.Request, exc: Exception
) -> fastapi.responses.Response:
    errors: Sequence | str
    logged: Sequence | str
    if isinstance(exc, (RequestValidationError, pydantic.ValidationError)):
        # The client sent the data the response quotes back; the log keeps out
        # what it said, such as a mapping's keys.
        errors = bounded_validation_errors(exc)
        logged = loggable_validation_errors(exc)
    else:
        errors = logged = str(exc)

    # A request that misses the route's schema is the client's error; a bare
    # ValidationError means our own code built a model from bad data.
    logger.log(
        logging.WARNING if isinstance(exc, RequestValidationError) else logging.ERROR,
        f"Validation failed for {request.method} {redact_url(request.url.path)}: "
        f"{logged}. Fix the request payload and try again.",
    )

    response_content = {
        "message": f"Invalid data for {request.method} {request.url.path}",
        "detail": errors,
        "hint": "Ensure the request matches the API schema.",
    }

    content_json = json.dumps(response_content, default=str)

    return fastapi.responses.Response(
        content=content_json,
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        media_type="application/json",
    )
