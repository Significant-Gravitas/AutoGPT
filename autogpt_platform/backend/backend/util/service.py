import asyncio
import inspect
import itertools
import logging
import os
import signal
import sys
import threading
import time
import typing
from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Iterator
from contextlib import (
    AbstractContextManager,
    asynccontextmanager,
    contextmanager,
    nullcontext,
)
from functools import update_wrapper
from time import monotonic
from typing import (
    Any,
    Awaitable,
    Callable,
    ClassVar,
    Concatenate,
    Coroutine,
    Optional,
    ParamSpec,
    Tuple,
    Type,
    TypeVar,
    cast,
    get_type_hints,
    overload,
)

import httpx
import uvicorn
from fastapi import FastAPI, Request, responses
from prisma.errors import DataError, UniqueViolationError
from pydantic import BaseModel, TypeAdapter, ValidationError, create_model
from sentry_sdk.api import capture_exception as _sentry_capture_exception
from starlette.types import ASGIApp
from tenacity import RetryCallState
from tenacity.stop import stop_base

import backend.util.exceptions as exceptions
from backend.api.middleware.fastapi_guard_wiring import attach_guard
from backend.api.utils.validation_errors import describe_validation_error
from backend.data import redis_client
from backend.data.db_errors import DatabaseConnectionError, DatabasePoolBusyError
from backend.monitoring.instrumentation import instrument_fastapi
from backend.util import tracing
from backend.util.json import to_dict
from backend.util.metrics import sentry_init
from backend.util.process import AppProcess, freeze_startup_heap
from backend.util.request import HTTPServerError as RequestHTTPServerError
from backend.util.request_credentials import remember_request_credentials
from backend.util.retry import (
    alert_due,
    conn_retry,
    create_retry_decorator,
    is_shutting_down,
    send_critical_alert_in_background,
    stop_retry_loops,
)
from backend.util.rpc_metrics import (
    CALL_ATTEMPT_HEADER,
    CallsInFlight,
    answer_status,
    call_attempt,
    count_attempt,
    count_busy_answer,
    report_calls_in_flight_at_shutdown,
    watch_loop_lag,
)
from backend.util.service_auth import internal_auth_headers, require_internal_key
from backend.util.settings import Config, get_service_name

logger = logging.getLogger(__name__)
T = TypeVar("T")
C = TypeVar("C", bound=Callable)

config = Config()
api_host = config.pyro_host
api_comm_retry = config.pyro_client_comm_retry
api_comm_timeout = config.pyro_client_comm_timeout
api_call_timeout = config.rpc_client_call_timeout
api_comm_max_wait = config.pyro_client_max_wait
# A client retires an idle pooled connection long before the server closes it: a
# call written into a connection as the server closes it fails with httpx.ReadError.
rpc_server_keepalive_seconds = 60
rpc_client_keepalive_expiry_seconds = rpc_server_keepalive_seconds / 2
# A call answered busy, on locks a change held past its lock wait
# (`ScopeLocksBusyError`) or by a pool with no connection free
# (`DatabasePoolBusyError`), is tried this many times in all: a change stuck
# holding the locks then fails a checked write, and a pool that stays busy any
# call, within about half a minute, instead of the call being sent again until
# its deadline (`_CallDeadline`), each try holding one of the database
# manager's request slots, or its pool, for its whole wait.
BUSY_ANSWER_ATTEMPTS = 3
# How long the RPC server, told to stop, keeps answering the calls it has
# before it cuts them: past the 30 s a checked write's transaction may last
# (`backend.data.db.TRANSACTION_TIMEOUT`), and under the pod's grace period,
# which also covers the pause before the signal (the infra repo's preStop).
RPC_GRACEFUL_SHUTDOWN_SECONDS = 45
# Set on an answer the client may send its call again for
# (`AppService._handle_internal_http_error`, ``retried``). The server decides
# which of its errors pass; the client sends a call again on this header
# alone, whatever the error's class.
ASK_AGAIN_HEADER = "X-Ask-Again"
# Set on the error a call ended in when its answer carried `ASK_AGAIN_HEADER`.
_ASKED_AGAIN = "asked_again"


def _validate_no_prisma_objects(obj: Any, path: str = "result") -> None:
    """
    Recursively validate that no Prisma objects are being returned from service methods.
    This enforces proper separation of layers - only application models should cross service boundaries.
    """
    if obj is None:
        return

    # Check if it's a Prisma model object
    if hasattr(obj, "__class__") and hasattr(obj.__class__, "__module__"):
        module_name = obj.__class__.__module__
        if module_name and "prisma.models" in module_name:
            raise ValueError(
                f"Prisma object {obj.__class__.__name__} found in {path}. "
                "Service methods must return application models, not Prisma objects. "
                f"Use {obj.__class__.__name__}.from_db() to convert to application model."
            )

    # Recursively check collections
    if isinstance(obj, (list, tuple)):
        for i, item in enumerate(obj):
            _validate_no_prisma_objects(item, f"{path}[{i}]")
    elif isinstance(obj, dict):
        for key, value in obj.items():
            _validate_no_prisma_objects(value, f"{path}['{key}']")


P = ParamSpec("P")
R = TypeVar("R")
EXPOSED_FLAG = "__exposed__"


def expose(func: C) -> C:
    func = getattr(func, "__func__", func)
    setattr(func, EXPOSED_FLAG, True)
    return func


def resolve_type_hints(func: Callable[..., Any]) -> dict[str, Any]:
    """Type hints of ``func`` evaluated in its *defining* module.

    Exposed service functions are plain functions from other modules (or
    stubs wrapping them via ``update_wrapper``), and those modules may use
    ``from __future__ import annotations``. ``inspect.signature`` then yields
    string annotations such as ``"SomeRecord | None"`` that neither
    ``create_model`` nor ``TypeAdapter`` can resolve from here — the request
    model would reject model-valued arguments and the client would hand
    back raw dicts. Unwrapping to the original function and using
    ``typing.get_type_hints`` evaluates the strings where the names live.
    Falls back to the raw annotations when evaluation is impossible.
    """
    target = inspect.unwrap(func)
    target = getattr(target, "__func__", target)
    try:
        return typing.get_type_hints(target, include_extras=True)
    except Exception:
        try:
            return typing.get_type_hints(func, include_extras=True)
        except Exception:
            return {}


# --------------------------------------------------
# AppService for IPC service based on HTTP request through FastAPI
# --------------------------------------------------
class BaseAppService(AppProcess, ABC):
    # Created by `run()`, so a service stopped before then has none.
    _shared_event_loop: asyncio.AbstractEventLoop | None = None

    @property
    def shared_event_loop(self) -> asyncio.AbstractEventLoop:
        if self._shared_event_loop is None:
            raise AttributeError(
                f"[{self.service_name}] has no event loop before run()"
            )
        return self._shared_event_loop

    @shared_event_loop.setter
    def shared_event_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._shared_event_loop = loop

    @classmethod
    @abstractmethod
    def get_port(cls) -> int:
        pass

    @classmethod
    def get_host(cls) -> str:
        source_host = os.environ.get(f"{get_service_name().upper()}_HOST", api_host)
        target_host = os.environ.get(f"{cls.__name__.upper()}_HOST", api_host)

        if source_host == target_host and source_host != api_host:
            logger.warning(
                f"Service {cls.__name__} is the same host as the source service."
                f"Use the localhost of {api_host} instead."
            )
            return api_host

        return target_host

    def run_service(self) -> None:
        # HACK: run the main event loop outside the main thread to disable Uvicorn's
        # internal signal handlers, since there is no config option for this :(
        shared_asyncio_thread = threading.Thread(
            target=self._run_shared_event_loop,
            daemon=True,
            name=f"{self.service_name}-shared-event-loop",
        )
        shared_asyncio_thread.start()
        shared_asyncio_thread.join()

    def _run_shared_event_loop(self) -> None:
        try:
            self.shared_event_loop.run_forever()
        finally:
            logger.info(f"[{self.service_name}] 🛑 Shared event loop stopped")
            try:
                self.shared_event_loop.run_until_complete(
                    self.shared_event_loop.shutdown_asyncgens()
                )
            except Exception:
                logger.warning(
                    f"[{self.service_name}] shutdown_asyncgens failed during teardown",
                    exc_info=True,
                )
            finally:
                self.shared_event_loop.close()  # ensure held resources are released

    def run_and_wait(
        self, coro: Coroutine[Any, Any, T], timeout: float | None = None
    ) -> T:
        return asyncio.run_coroutine_threadsafe(coro, self.shared_event_loop).result(
            timeout
        )

    def run(self):
        self.shared_event_loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self.shared_event_loop)

    def cleanup(self):
        """
        **💡 Overriding `AppService.lifespan` may be a more convenient option.**

        Implement this method on a subclass to do post-execution cleanup,
        e.g. disconnecting from a database or terminating child processes.

        **Note:** if you override this method in a subclass, it must call
        `super().cleanup()` *at the end*!
        """
        # Stop the shared event loop to allow resource clean-up. The loop
        # thread closes the loop right after run_forever() returns, so a
        # closed loop here means that thread is already gone (loop crash or
        # repeated cleanup) and there is nothing left to stop — scheduling
        # onto it would raise "Event loop is closed" mid-shutdown.
        loop = self._shared_event_loop
        if loop is not None and not loop.is_closed():
            try:
                loop.call_soon_threadsafe(loop.stop)
            except RuntimeError:
                # The loop thread closed the loop between the check above and
                # the scheduling call; equivalent to the is_closed() case.
                logger.warning(
                    f"[{self.service_name}] event loop closed before its stop "
                    "could be scheduled; continuing cleanup"
                )

        super().cleanup()


class RemoteCallExtras(BaseModel):
    """Structured extras that can ride alongside a ``RemoteCallError``.

    Each field here must be JSON-safe and explicitly typed — ``Any`` is
    deliberately avoided so non-serializable payloads fail at model
    validation time instead of inside FastAPI's JSON encoder. Add new
    fields here (rather than re-typing to ``Any``) when a new exception
    type needs to preserve structured state across RPC.
    """

    # GraphValidationError.node_errors — dict[node_id, dict[field, error_msg]]
    node_errors: Optional[dict[str, dict[str, str]]] = None


class RemoteCallError(BaseModel):
    type: str = "RemoteCallError"
    # Matched only against exception classes the client has already loaded.
    module: Optional[str] = None
    args: Optional[Tuple[Any, ...]] = None
    # Optional extras for exception types that carry structured attributes
    # beyond ``exc.args``. When set, the client-side handler uses these to
    # reconstruct the exception with the original attributes.
    # Currently used by ``GraphValidationError.node_errors`` so the
    # copilot's credential-race fallback can distinguish credential
    # failures from other graph validation errors over RPC.
    extras: Optional[RemoteCallExtras] = None


class ValidationFailure(Exception):
    """Stands in for a pydantic ``ValidationError`` in a service's log, with its
    traceback: its message says where and why validation failed, but not what
    failed it, which pydantic's own message quotes. The traceback's frames still
    go to Sentry with their variables, which its scrubber masks as in any
    event."""

    @classmethod
    def of(cls, exc: ValidationError) -> "ValidationFailure":
        return cls(describe_validation_error(exc)).with_traceback(exc.__traceback__)


class UnhealthyServiceError(ValueError):
    def __init__(
        self, message: str = "Service is unhealthy or not ready", log: bool = True
    ):
        msg = f"[{get_service_name()}] - {message}"
        super().__init__(msg)
        self.message = msg
        if log:
            logger.error(self.message)

    def __str__(self):
        return self.message


class HTTPClientError(Exception):
    """An answer of 4xx status whose error the client couldn't rebuild."""

    def __init__(self, status_code: int, message: str):
        self.status_code = status_code
        super().__init__(f"HTTP {status_code}: {message}")


class MissingRouteError(HTTPClientError):
    """The server has no route for the method, e.g. it is on an older release."""

    def __init__(self, method_name: str, base_url: str):
        super().__init__(
            404,
            f"{base_url} has no RPC route '{method_name}'; it may be on an older release",
        )


class HTTPServerError(Exception):
    """An answer of 5xx status whose error the client couldn't rebuild. Like
    any answer, it is sent again only when the server said to ask again
    (`ASK_AGAIN_HEADER`)."""

    def __init__(self, status_code: int, message: str):
        self.status_code = status_code
        super().__init__(f"HTTP {status_code}: {message}")


EXCEPTION_MAPPING = {
    e.__name__: e
    for e in [
        ValueError,
        DataError,
        RuntimeError,
        TimeoutError,
        ConnectionError,
        UnhealthyServiceError,
        HTTPClientError,
        HTTPServerError,
        UniqueViolationError,
        *[
            ErrorType
            for _, ErrorType in inspect.getmembers(exceptions)
            if inspect.isclass(ErrorType)
            and issubclass(ErrorType, Exception)
            and ErrorType.__module__ == exceptions.__name__
        ],
    ]
}


class AppService(BaseAppService, ABC):
    fastapi_app: FastAPI
    http_server: uvicorn.Server | None = None
    log_level: str = "info"
    # Told to stop, it answers the calls it has for this long; a parent
    # stopping it (`AppProcess.stop`) waits that out before it kills it.
    drain_seconds: ClassVar[float] = RPC_GRACEFUL_SHUTDOWN_SECONDS
    # Middleware of the service's own, inside the internal key check: each
    # takes the app it wraps, as Starlette's do.
    call_middleware: tuple[Callable[[ASGIApp], ASGIApp], ...] = ()

    def answering_a_call(self) -> AbstractContextManager[None]:
        """Entered around each call the service answers, inside the call's
        own context; nothing by default. The database manager tracks the
        call's writes there (`DatabaseManager.answering_a_call`)."""
        return nullcontext()

    def set_log_level(self, log_level: str):
        """Set the uvicorn log level. Returns self for chaining."""
        self.log_level = log_level
        return self

    @staticmethod
    def _handle_internal_http_error(
        status_code: int = 500, log_error: bool = True, retried: bool = False
    ):
        """``retried`` marks a failure the clients send their call again for:
        its answer carries `ASK_AGAIN_HEADER`, and it is logged as a warning
        without a traceback, so an outage logs no error per attempt."""

        def handler(request: Request, exc: Exception):
            if isinstance(exc, exceptions.ScopeLocksBusyError) and request is not None:
                count_busy_answer(
                    getattr(request.app.state, "service_name", "unknown"),
                    request.url.path.lstrip("/"),
                    exc.lock,
                )
            if log_error:
                logged = (
                    ValidationFailure.of(exc)
                    if isinstance(exc, ValidationError)
                    else exc
                )
                if retried:
                    logger.warning(
                        f"{request.method} {request.url.path} failed: {logged}"
                    )
                elif status_code >= 500:
                    logger.error(
                        f"{request.method} {request.url.path} failed: {logged}",
                        exc_info=logged,
                    )
                else:
                    logger.warning(
                        f"{request.method} {request.url.path} failed: {logged}",
                        exc_info=logged,
                    )
            extras: Optional[RemoteCallExtras] = None
            if isinstance(exc, exceptions.GraphValidationError):
                # ``exc.args`` only preserves the top-level message; the
                # structured ``node_errors`` mapping needs to ride along
                # in ``extras`` so the client can rebuild the original
                # exception state (used by the copilot credential-race
                # fallback to distinguish credential failures from other
                # validation errors).
                # Normalise to plain ``dict[str, dict[str, str]]`` so
                # Pydantic validation enforces the JSON-safe shape —
                # any non-serializable sneak-in fails here instead of
                # inside the JSON encoder.
                extras = RemoteCallExtras(
                    node_errors={
                        node_id: dict(errors)
                        for node_id, errors in exc.node_errors.items()
                    },
                )
            return responses.JSONResponse(
                status_code=status_code,
                content=RemoteCallError(
                    type=str(exc.__class__.__name__),
                    module=exc.__class__.__module__,
                    args=exc.args or (str(exc),),
                    extras=extras,
                ).model_dump(),
                headers={ASK_AGAIN_HEADER: "1"} if retried else None,
            )

        return handler

    def _create_fastapi_endpoint(self, func: Callable) -> Callable:
        """
        Generates a FastAPI endpoint for the given function, handling default and optional parameters.

        :param func: The original function (sync/async, bound or unbound)
        :return: A FastAPI endpoint function.
        """
        sig = inspect.signature(func)
        hints = resolve_type_hints(func)
        fields = {}

        is_bound_method = False
        for name, param in sig.parameters.items():
            if name in ("self", "cls"):
                is_bound_method = True
                continue

            # Use the resolved annotation or fallback to str if not specified.
            # ``resolve_type_hints`` evaluates string annotations (modules
            # using ``from __future__ import annotations``) in the defining
            # module's namespace; the raw signature would leave model names
            # as strings that a dynamic model created here cannot resolve.
            annotation = hints.get(
                name,
                (
                    param.annotation
                    if param.annotation != inspect.Parameter.empty
                    else str
                ),
            )

            # If a default value is provided, use it; otherwise, mark the field as required with '...'
            default = param.default if param.default != inspect.Parameter.empty else ...

            fields[name] = (annotation, default)

        # Dynamically create a Pydantic model for the request body
        RequestBodyModel = create_model("RequestBodyModel", **fields)
        f = func.__get__(self) if is_bound_method else func

        if asyncio.iscoroutinefunction(f):

            async def async_endpoint(body: RequestBodyModel):  # type: ignore #RequestBodyModel being variable
                with self.answering_a_call():
                    result = await f(
                        **{
                            name: getattr(body, name)
                            for name in type(body).model_fields
                        }
                    )
                _validate_no_prisma_objects(result, f"{func.__name__} result")
                return result

            return async_endpoint
        else:

            def sync_endpoint(body: RequestBodyModel):  # type: ignore #RequestBodyModel being variable
                with self.answering_a_call():
                    result = f(
                        **{
                            name: getattr(body, name)
                            for name in type(body).model_fields
                        }
                    )
                _validate_no_prisma_objects(result, f"{func.__name__} result")
                return result

            return sync_endpoint

    @classmethod
    def _register_exception_handlers(cls, app: FastAPI) -> None:
        app.add_exception_handler(ValueError, cls._handle_internal_http_error(400))
        app.add_exception_handler(
            exceptions.NotFoundError, cls._handle_internal_http_error(404)
        )
        # Not the catch-all: its 500 logs an error, and the server then drops
        # the connection, failing the caller's next call on it.
        app.add_exception_handler(
            exceptions.ConflictError, cls._handle_internal_http_error(409)
        )
        app.add_exception_handler(
            exceptions.PrivateConflictError,
            cls._handle_internal_http_error(409, log_error=False),
        )
        # An answer the store expects: a sign-in goes on without the record.
        app.add_exception_handler(
            exceptions.UnreadableIntegrationsError,
            cls._handle_internal_http_error(409, log_error=False),
        )
        app.add_exception_handler(DataError, cls._handle_internal_http_error(400))
        for passing in ASKED_AGAIN_ERRORS:
            app.add_exception_handler(
                passing, cls._handle_internal_http_error(503, retried=True)
            )
        app.add_exception_handler(
            UniqueViolationError, cls._handle_internal_http_error(400)
        )
        app.add_exception_handler(
            exceptions.MissingConfigError, cls._handle_internal_http_error(503)
        )
        # A change that waited out its bound for its locks: nothing changed,
        # and the person who made it is told to try again (logged where raised).
        # An answer, not "ask again": the client doesn't send it again.
        app.add_exception_handler(
            exceptions.OrganizationBusyError,
            cls._handle_internal_http_error(503, log_error=False),
        )
        # A health check's failure, which logs itself when raised.
        app.add_exception_handler(
            UnhealthyServiceError, cls._handle_internal_http_error(503, log_error=False)
        )
        app.add_exception_handler(Exception, cls._handle_internal_http_error(500))

    @conn_retry("FastAPI server", "Running FastAPI server")
    def __start_fastapi(self):
        logger.info(
            f"[{self.service_name}] Starting RPC server at http://{api_host}:{self.get_port()}"
        )

        self.http_server = uvicorn.Server(
            uvicorn.Config(
                self.fastapi_app,
                host=api_host,
                port=self.get_port(),
                timeout_keep_alive=rpc_server_keepalive_seconds,
                timeout_graceful_shutdown=RPC_GRACEFUL_SHUTDOWN_SECONDS,
                log_config=None,  # Explicitly None to avoid uvicorn replacing the logger.
                log_level=self.log_level,
            )
        )
        self.run_and_wait(self.http_server.serve())

        # Perform clean-up when the server exits
        if not self._cleaned_up:
            self._cleaned_up = True
            logger.info(f"[{self.service_name}] 🧹 Running cleanup")
            self.cleanup()
            logger.info(f"[{self.service_name}] ✅ Cleanup done")

    def _self_terminate(self, signum: int, frame):
        """Pass SIGTERM to Uvicorn so it can shut down gracefully"""
        stop_retry_loops()
        signame = signal.Signals(signum).name
        if not self._shutting_down:
            self._shutting_down = True
            if self.http_server:
                logger.info(
                    f"[{self.service_name}] 🛑 Received {signame} ({signum}) - "
                    "Entering RPC server graceful shutdown"
                )
                self.http_server.handle_exit(signum, frame)  # stop accepting requests
                # After the server is told, so counting can't keep it from
                # stopping; `_calls_in_flight` is built with the app, before
                # the server that's running.
                try:
                    report_calls_in_flight_at_shutdown(
                        self.service_name, self._calls_in_flight
                    )
                except Exception:
                    logger.exception(
                        f"[{self.service_name}] Counting the calls in flight failed"
                    )

                # NOTE: Actually stopping the process is triggered by:
                # 1. The call to self.cleanup() at the end of __start_fastapi() 👆🏼
                # 2. BaseAppService.cleanup() stopping the shared event loop
            else:
                logger.warning(
                    f"[{self.service_name}] {signame} received before HTTP server init."
                    " Terminating..."
                )
                sys.exit(0)

        else:
            # Expedite shutdown on second SIGTERM
            logger.info(
                f"[{self.service_name}] 🛑🛑 Received {signame} ({signum}), "
                "but shutdown is already underway. Terminating..."
            )
            sys.exit(0)

    @asynccontextmanager
    async def lifespan(self, app: FastAPI):
        """
        The FastAPI/Uvicorn server's lifespan manager, used for setup and shutdown.

        You can extend and use this in a subclass like:
        ```
        @asynccontextmanager
        async def lifespan(self, app: FastAPI):
            async with super().lifespan(app):
                await db.connect()
                yield
                await db.disconnect()
        ```
        """
        # Startup - this runs before Uvicorn starts accepting connections.
        # Eager connect so we fail-fast if Redis is unreachable, mirroring
        # the db.connect()/db.disconnect() pattern subclasses use below.
        await redis_client.get_redis_async()

        yield

        # Close the cluster client so asyncio's GC doesn't emit "Unclosed
        # ClusterNode" warnings at interpreter shutdown. Wrapped so a wedged
        # socket close doesn't block subclass-level db.disconnect calls.
        try:
            await redis_client.disconnect_async()
        except Exception:
            logger.warning(
                f"[{self.service_name}] redis_client.disconnect_async failed",
                exc_info=True,
            )

        # Shutdown - this runs when FastAPI/Uvicorn shuts down
        logger.info(f"[{self.service_name}] ✅ FastAPI has finished")

    async def health_check(self) -> str:
        """A method to check the health of the process."""
        return "OK"

    async def _readiness(self) -> str:
        """The health check the routes answer: failed from the moment the
        server is told to stop (`_self_terminate`), so it leaves rotation
        while it finishes the calls it has. A check already under way when
        it is told fails too: looked at again once the check is done."""
        if self._shutting_down:
            raise UnhealthyServiceError("Shutting down", log=False)
        health = await self.health_check()
        if self._shutting_down:
            raise UnhealthyServiceError("Shutting down", log=False)
        return health

    def run(self):
        sentry_init()
        super().run()

        self.fastapi_app = self.build_fastapi_app()

        # Start the FastAPI server in a separate thread.
        api_thread = threading.Thread(
            target=self.__start_fastapi,
            daemon=True,
            name=f"{self.service_name}-http-server",
        )
        api_thread.start()

        # Run the main service loop (blocking).
        self.run_service()

    def build_fastapi_app(self) -> FastAPI:
        """The service's HTTP app: one POST route per exposed method, the
        health checks and metrics, and nothing else."""
        app = FastAPI(lifespan=self._serving_lifespan)
        # What the error handlers count a busy answer under.
        app.state.service_name = self.service_name
        # The calls being handled, by method, for the count made at SIGTERM.
        self._calls_in_flight: Counter[str] = Counter()

        # Add Prometheus instrumentation to all services
        try:
            instrument_fastapi(
                app,
                service_name=self.service_name,
                expose_endpoint=True,
                endpoint="/metrics",
                include_in_schema=False,
            )
        except ImportError:
            logger.warning(
                f"Prometheus instrumentation not available for {self.service_name}"
            )
        except Exception as e:
            logger.error(
                f"Failed to instrument {self.service_name} with Prometheus: {e}"
            )

        # Optional fastapi-guard security middleware (off unless both
        # AUTOGPT_GUARD_ENABLED and AUTOGPT_GUARD_INTERNAL_SERVICES are set)
        attach_guard(app, internal_service=True)

        # Register the exposed API routes.
        exposed: set[str] = set()
        for attr_name, attr in vars(type(self)).items():
            if getattr(attr, EXPOSED_FLAG, False):
                route_path = f"/{attr_name}"
                app.add_api_route(
                    route_path,
                    self._create_fastapi_endpoint(attr),
                    methods=["POST"],
                )
                exposed.add(attr_name)
        app.add_api_route("/health_check", self._readiness, methods=["POST", "GET"])
        app.add_api_route(
            "/health_check_async", self._readiness, methods=["POST", "GET"]
        )
        self._register_exception_handlers(app)
        for middleware in self.call_middleware:
            app.add_middleware(middleware)
        app.add_middleware(
            CallsInFlight,
            service=self.service_name,
            in_flight=self._calls_in_flight,
            methods=frozenset(exposed),
        )
        remember_request_credentials(app)
        # Last, so it is the outermost middleware: every request but the health
        # checks and /metrics needs the internal key before anything reads it.
        # `CallsInFlight` trusts a call's `X-Call-Attempt`, which keyed writes
        # read to tell a resend, only because of this order
        # (`rpc_metrics_test.py` pins it).
        require_internal_key(app, self.service_name)
        return app

    @asynccontextmanager
    async def _serving_lifespan(self, app: FastAPI):
        async with self.lifespan(app):
            # After every subclass's startup, so its long-lived state is frozen too.
            freeze_startup_heap()
            loop_lag = asyncio.create_task(watch_loop_lag(self.service_name))
            try:
                yield
            finally:
                loop_lag.cancel()
                await asyncio.gather(loop_lag, return_exceptions=True)


# --------------------------------------------------
# HTTP Client utilities for dynamic service client abstraction
# --------------------------------------------------
AS = TypeVar("AS", bound=AppService)


class AppServiceClient(ABC):
    @classmethod
    @abstractmethod
    def get_service_type(cls) -> Type[AppService]:
        pass

    @classmethod
    def call_headers(cls) -> dict[str, str]:
        """Headers a call made now carries besides the internal key, read as it
        is sent: what the caller's context says about the call, such as whom
        it acts for. None here; a client whose service reads one overrides
        this."""
        return {}

    def health_check(self):
        pass

    async def health_check_async(self):
        pass

    def close(self):
        pass


ASC = TypeVar("ASC", bound=AppServiceClient)


def _build_return_adapter(
    func: Callable[..., Any], annotation: Any, method_name: str
) -> TypeAdapter | None:
    """Build the TypeAdapter that validates an RPC method's return value.

    A return annotation written as a forward reference — ``list["SomeModel"]`` —
    arrives here as ``list[ForwardRef("SomeModel")]``, and pydantic resolves that
    name against the namespace of whoever builds the adapter, which is this module
    rather than the one that declared the endpoint. Such an adapter is never fully
    defined, so validating with it raises ``PydanticUserError`` on *every* call.
    Re-resolving the hints against the declaring module fixes those.

    Returns ``None`` when no usable adapter can be built, so the call falls back to
    the raw payload (as a failed validation already does) with one warning at client
    build time instead of an exception on every request.
    """
    adapter = _usable_adapter(annotation)
    if adapter is not None:
        return adapter

    try:
        # include_extras keeps Annotated metadata — a constraint or discriminator
        # carried there is part of the validation contract.
        resolved = get_type_hints(inspect.unwrap(func), include_extras=True).get(
            "return", annotation
        )
    except Exception as e:
        logger.warning(
            f"RPC return annotation {annotation!r} of {method_name} could not be "
            f"resolved ({type(e).__name__}: {e}); returning results unvalidated"
        )
        return None

    adapter = _usable_adapter(resolved)
    if adapter is None:
        logger.warning(
            f"RPC return annotation {annotation!r} of {method_name} has no usable "
            "TypeAdapter; returning results unvalidated"
        )
    return adapter


def _usable_adapter(annotation: Any) -> TypeAdapter | None:
    """A TypeAdapter for *annotation*, or None if it cannot be built or rebuilt.

    ``rebuild()`` returns None when the adapter is already complete and False when
    it still has unresolved references.
    """
    try:
        adapter = TypeAdapter(annotation)
        return None if adapter.rebuild(raise_errors=False) is False else adapter
    except Exception:
        return None


def _send_trace_headers(request: httpx.Request) -> None:
    """Carry the caller's trace to the service, whose request transaction then
    continues it. Runs inside the HTTP client span, which becomes the parent."""
    request.headers.update(tracing.trace_propagation_headers())


async def _send_trace_headers_async(request: httpx.Request) -> None:
    _send_trace_headers(request)


@conn_retry("AppService client", "Creating service client", max_retry=api_comm_retry)
def get_service_client(
    service_client_type: Type[ASC],
    call_timeout: int | None = api_call_timeout,
    request_retry: bool = False,
) -> ASC:

    def _call_headers() -> dict[str, str]:
        """A method call's headers: the service's own, and the attempt's
        number (`rpc_metrics.CALL_ATTEMPT_HEADER`)."""
        return {
            **service_client_type.call_headers(),
            CALL_ATTEMPT_HEADER: str(call_attempt.get()),
        }

    def _counted(
        fn: Callable[..., Any], attempts: Iterator[int] | None = None
    ) -> Callable[..., Any]:
        """*fn*, one attempt of a call, counted by how it ended
        (`rpc_metrics.count_attempt`), its number in `call_attempt` for the
        header it sends. *fn* takes the method's name first, then anything
        else it is passed. *attempts*
        numbers a call's attempts across its retries; without it every call
        is a first attempt."""
        service = service_client_type.get_service_type().__name__

        @contextmanager
        def one_attempt(method_name: str) -> Iterator[None]:
            """An attempt of *method_name*: its number in `call_attempt`, and
            counted by how it ended, with the answer's status it read."""
            attempt = next(attempts) if attempts is not None else 1
            attempt_token = call_attempt.set(attempt)
            status_token = answer_status.set(None)
            try:
                yield
            except BaseException as error:
                count_attempt(service, method_name, attempt, error)
                raise
            else:
                count_attempt(service, method_name, attempt, None)
            finally:
                answer_status.reset(status_token)
                call_attempt.reset(attempt_token)

        if inspect.iscoroutinefunction(fn):

            async def attempt_async(
                self: Any, method_name: str, *args: Any, **kwargs: Any
            ) -> Any:
                with one_attempt(method_name):
                    return await fn(self, method_name, *args, **kwargs)

            return attempt_async

        def attempt_sync(self: Any, method_name: str, *args: Any, **kwargs: Any) -> Any:
            with one_attempt(method_name):
                return fn(self, method_name, *args, **kwargs)

        return attempt_sync

    def _numbered_per_call(
        fn: Callable[..., R],
        service: str,
        retry: Callable[[str, "_CallDeadline"], Callable[..., Any]],
    ) -> Callable[..., R]:
        """*fn* retried by the decorator *retry* builds, built afresh for each
        call from its method's name and its deadline: its attempts are
        numbered from one (`_counted`), what the retry keeps is that call's
        alone, and no attempt is sent once its deadline has passed
        (`_CallDeadline.unsent_once_passed`): a call whose wait carried it
        past it is reported as given up there, and raises its last error."""

        def retrying(method_name: str, deadline: "_CallDeadline") -> Any:
            return retry(method_name, deadline)(
                deadline.unsent_once_passed(
                    _counted(fn, itertools.count(1)), method_name
                )
            )

        if inspect.iscoroutinefunction(fn):

            async def call_async(self: Any, method_name: str, **kwargs: Any) -> Any:
                deadline = _CallDeadline()
                try:
                    return await retrying(method_name, deadline)(
                        self, method_name, **kwargs
                    )
                except _DeadlinePassed:
                    pass
                raise deadline.ran_out(service, method_name)

            return cast(Callable[..., R], call_async)

        def call_sync(self: Any, method_name: str, **kwargs: Any) -> Any:
            deadline = _CallDeadline()
            try:
                return retrying(method_name, deadline)(self, method_name, **kwargs)
            except _DeadlinePassed:
                pass
            raise deadline.ran_out(service, method_name)

        return cast(Callable[..., R], call_sync)

    def _maybe_retry(fn: Callable[..., R]) -> Callable[..., R]:
        """*fn*, each attempt counted and numbered (`_counted`), and, for a
        retrying client, sent again as `_sent_again` says, within its call's
        deadline (`_CallDeadline`) and ``BUSY_ANSWER_ATTEMPTS`` busy answers;
        a call that runs out of either is reported (`_report_given_up`).

        A retried call goes through these, from the outside in:

        1. ``call_async`` or ``call_sync`` (`_numbered_per_call`) makes the
           call's deadline and the rest, afresh for each call; a call whose
           wait carried it past its deadline raises its last error here.
        2. The retry (``sending_again``) sends the attempt again as
           `_sent_again` says, until the busy limit or the deadline stops it.
        3. ``sent_async`` or ``sent_sync`` (`_CallDeadline.unsent_once_passed`)
           sends nothing once the deadline has passed.
        4. `_counted` numbers and counts the attempt, around *fn*, the HTTP
           request itself."""
        if not request_retry:
            return cast(Callable[..., R], _counted(fn))
        service = service_client_type.get_service_type().__name__

        def sending_again(
            method_name: str, deadline: "_CallDeadline"
        ) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
            busy = _BusyAnswerAttempts()
            return create_retry_decorator(
                max_attempts=None,
                max_wait=api_comm_max_wait,
                context=f"Service communication {service}",
                retry_if=_sent_again,
                # Stops are asked in turn until one says stop: the busy count
                # first, so a busy answer that also meets the deadline is
                # still counted, and reported as the busy limit.
                also_stop=busy | deadline,
                gave_up=lambda retry_state: _report_given_up(
                    service,
                    method_name,
                    deadline.sends,
                    busy.busy >= BUSY_ANSWER_ATTEMPTS,
                    deadline.started_at,
                    _last_error(retry_state),
                ),
            )

        return _numbered_per_call(fn, service, sending_again)

    class DynamicClient:
        def __init__(self) -> None:
            service_type = service_client_type.get_service_type()
            host = service_type.get_host()
            port = service_type.get_port()
            self.base_url = f"http://{host}:{port}".rstrip("/")
            self._headers = internal_auth_headers()
            self._connection_failure_count = 0
            self._last_client_reset = 0
            self._async_clients = {}  # None key for default async client
            self._sync_clients = {}  # For sync clients (no event loop concept)

        # trust_env=False: an HTTP_PROXY meant for outbound traffic must never
        # carry these plain-HTTP calls, nor the internal key they hold.
        def _create_sync_client(self) -> httpx.Client:
            return httpx.Client(
                base_url=self.base_url,
                headers=self._headers,
                trust_env=False,
                timeout=call_timeout,
                limits=httpx.Limits(
                    max_keepalive_connections=200,  # 10x default for async concurrent calls
                    max_connections=500,  # High limit for burst handling
                    keepalive_expiry=rpc_client_keepalive_expiry_seconds,
                ),
                event_hooks={"request": [_send_trace_headers]},
            )

        def _create_async_client(self) -> httpx.AsyncClient:
            return httpx.AsyncClient(
                base_url=self.base_url,
                headers=self._headers,
                trust_env=False,
                timeout=call_timeout,
                limits=httpx.Limits(
                    max_keepalive_connections=200,  # 10x default for async concurrent calls
                    max_connections=500,  # High limit for burst handling
                    keepalive_expiry=rpc_client_keepalive_expiry_seconds,
                ),
                event_hooks={"request": [_send_trace_headers_async]},
            )

        @property
        def sync_client(self) -> httpx.Client:
            """Get the sync client (thread-safe singleton)."""
            # Use service name as key for better identification
            service_name = service_client_type.get_service_type().__name__
            if client := self._sync_clients.get(service_name):
                return client
            return self._sync_clients.setdefault(
                service_name, self._create_sync_client()
            )

        @property
        def async_client(self) -> httpx.AsyncClient:
            """Get the appropriate async client for the current context.

            Returns per-event-loop client when in async context,
            falls back to default client otherwise.
            """
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                # No event loop, use None as default key
                loop = None

            if client := self._async_clients.get(loop):
                return client
            return self._async_clients.setdefault(loop, self._create_async_client())

        def _handle_connection_error(self, error: Exception) -> None:
            """Handle connection errors and implement self-healing"""
            self._connection_failure_count += 1
            current_time = time.time()

            # If we've had 3+ failures, and it's been more than 30 seconds since last reset
            if (
                self._connection_failure_count >= 3
                and current_time - self._last_client_reset > 30
            ):
                logger.warning(
                    f"Connection failures detected ({self._connection_failure_count}), recreating HTTP clients"
                )

                # Clear cached clients to force recreation on next access
                # Only recreate when there's actually a problem
                self._sync_clients.clear()
                self._async_clients.clear()

                # Reset counters
                self._connection_failure_count = 0
                self._last_client_reset = current_time

        def _handle_call_method_response(
            self, *, response: httpx.Response, method_name: str
        ) -> Any:
            answer_status.set(response.status_code)
            try:
                response.raise_for_status()
                # Reset failure count on successful response
                self._connection_failure_count = 0
                return response.json()
            except httpx.HTTPStatusError as e:
                with _marked_if_asked_again(e.response):
                    self._raise_the_answers_error(e, method_name)

        def _raise_the_answers_error(
            self, e: httpx.HTTPStatusError, method_name: str
        ) -> typing.NoReturn:
            """Raise what an error answer says: the method's own error, rebuilt
            where the client has its class, else the answer's status as an
            error of its own."""
            status_code = e.response.status_code

            # Try to parse the error response as RemoteCallError for mapped exceptions
            error_response = None
            try:
                error_response = RemoteCallError.model_validate(e.response.json())
            except Exception:
                pass
            # FastAPI's own errors carry ``detail``; only a method's error names a type.
            if error_response and "type" not in error_response.model_fields_set:
                error_response = None

            exception_class = (
                _remote_error_class(error_response) if error_response else None
            )
            if error_response and exception_class:
                args = error_response.args or [str(e)]

                # Prisma DataError subclasses expect a dict `data` arg,
                # but RPC serialization only preserves the string message
                # from exc.args.  Wrap it in the expected structure so
                # the constructor doesn't crash on `.get()`.
                if issubclass(exception_class, DataError):
                    msg = str(args[0]) if args else str(e)
                    raise exception_class({"user_facing_error": {"message": msg}})

                # GraphValidationError carries a structured ``node_errors``
                # attribute that ``exc.args`` alone doesn't preserve.
                # If the server included it in ``extras``, thread it
                # back into the reconstructed exception.
                #
                # Identity check (``is``) is deliberate here — unlike the
                # DataError path above which uses ``issubclass`` to catch
                # all subclasses, GraphValidationError subclasses should
                # fall through to the generic ``raise exception_class(*args)``
                # below rather than silently losing their custom attributes.
                if exception_class is exceptions.GraphValidationError:
                    msg = str(args[0]) if args else str(e)
                    node_errors = (
                        error_response.extras.node_errors
                        if error_response.extras
                        else None
                    )
                    raise exception_class(msg, node_errors=node_errors)

                try:
                    rebuilt = exception_class(*args)
                except Exception:
                    logger.warning(
                        f"Cannot rebuild {exception_class.__module__}."
                        f"{exception_class.__name__} from its args over RPC; "
                        f"its __init__ must accept exc.args"
                    )
                else:
                    raise rebuilt

            # Otherwise categorize by HTTP status code. A 404 without an error
            # body is FastAPI's own: the server has no such route.
            if status_code == 404 and error_response is None:
                raise MissingRouteError(method_name, self.base_url)
            if 400 <= status_code < 500:
                raise HTTPClientError(status_code, str(e))
            elif 500 <= status_code < 600:
                raise HTTPServerError(status_code, str(e))
            else:
                # Other status codes (1xx, 2xx, 3xx) - re-raise original error
                raise e

        @_maybe_retry
        def _call_method_sync(self, method_name: str, **kwargs: Any) -> Any:
            try:
                return self._handle_call_method_response(
                    method_name=method_name,
                    response=self.sync_client.post(
                        method_name,
                        json=to_dict(kwargs),
                        headers=_call_headers(),
                    ),
                )
            except (httpx.ConnectError, httpx.ConnectTimeout) as e:
                self._handle_connection_error(e)
                raise

        @_maybe_retry
        async def _call_method_async(self, method_name: str, **kwargs: Any) -> Any:
            try:
                return self._handle_call_method_response(
                    method_name=method_name,
                    response=await self.async_client.post(
                        method_name,
                        json=to_dict(kwargs),
                        headers=_call_headers(),
                    ),
                )
            except (httpx.ConnectError, httpx.ConnectTimeout) as e:
                self._handle_connection_error(e)
                raise

        async def aclose(self) -> None:
            # Close all sync clients
            for client in self._sync_clients.values():
                client.close()
            self._sync_clients.clear()

            # Close all async clients (including default with None key)
            for client in self._async_clients.values():
                await client.aclose()
            self._async_clients.clear()

        def close(self) -> None:
            # Close all sync clients
            for client in self._sync_clients.values():
                client.close()
            self._sync_clients.clear()
            # Note: Cannot close async clients synchronously
            # They will be cleaned up by garbage collection

        def __del__(self):
            """Cleanup HTTP clients on garbage collection to prevent resource leaks."""
            try:
                # Close any remaining sync clients
                for client in self._sync_clients.values():
                    client.close()

                # Warn if async clients weren't properly closed
                if self._async_clients:
                    import warnings

                    warnings.warn(
                        "DynamicClient async clients not explicitly closed. "
                        "Call aclose() before destroying the client.",
                        ResourceWarning,
                        stacklevel=2,
                    )
            except Exception:
                # Silently ignore cleanup errors in __del__
                pass

        async def __aenter__(self):
            """Async context manager entry."""
            return self

        async def __aexit__(self, exc_type, exc_val, exc_tb):
            """Async context manager exit."""
            await self.aclose()

        def _get_params(
            self, signature: inspect.Signature, *args: Any, **kwargs: Any
        ) -> dict[str, Any]:
            if args:
                arg_names = list(signature.parameters.keys())
                if arg_names and arg_names[0] in ("self", "cls"):
                    arg_names = arg_names[1:]
                kwargs.update(dict(zip(arg_names, args)))
            return kwargs

        def _get_return(self, expected_return: TypeAdapter | None, result: Any) -> Any:
            """Validate and coerce the RPC result to the expected return type.

            Falls back to the raw result with a warning and Sentry capture if validation fails.
            """
            if expected_return:
                try:
                    return expected_return.validate_python(result)
                except Exception as e:
                    # Without the traceback: its frames hold the whole answer, such
                    # as a person's logins, and Sentry sends their variables. The
                    # scrubber knows a secret there only by its name or its shape.
                    failure = ValidationFailure(
                        describe_validation_error(e)
                        if isinstance(e, ValidationError)
                        else type(e).__name__
                    )
                    logger.warning(
                        f"RPC return type validation failed for {type(e).__name__}: "
                        f"{failure}"
                    )
                    _sentry_capture_exception(failure)
                    return result
            return result

        def __getattr__(self, name: str) -> Callable[..., Any]:
            original_func = getattr(service_client_type, name, None)
            if original_func is None:
                raise AttributeError(
                    f"Method {name} not found in {service_client_type}"
                )

            rpc_name = original_func.__name__
            sig = inspect.signature(original_func)
            ret_ann = resolve_type_hints(original_func).get(
                "return", sig.return_annotation
            )
            expected_return = (
                None
                if ret_ann is inspect.Signature.empty
                else _build_return_adapter(original_func, ret_ann, rpc_name)
            )

            if inspect.iscoroutinefunction(original_func):

                async def async_method(*args: P.args, **kwargs: P.kwargs):
                    params = self._get_params(sig, *args, **kwargs)
                    result = await self._call_method_async(rpc_name, **params)
                    return self._get_return(expected_return, result)

                return async_method

            else:

                def sync_method(*args: P.args, **kwargs: P.kwargs):
                    params = self._get_params(sig, *args, **kwargs)
                    result = self._call_method_sync(rpc_name, **params)
                    return self._get_return(expected_return, result)

                return sync_method

    client = cast(ASC, DynamicClient())

    return client


# What a server answers "ask again" (HTTP 503 with `ASK_AGAIN_HEADER`): a
# condition that passes, so the same call can succeed when sent again: a lost
# database connection, or a pool with no connection free (`DatabasePoolBusyError`,
# one of them); a lock or request slot a call outside a request waited out
# (`ScopeLocksBusyError`); Redis or a webhook's setup lock out of reach; an
# expert whose hire couldn't reattach its triggers. Anything else a method
# raises is its answer, and a new passing condition joins this.
ASKED_AGAIN_ERRORS: tuple[type[Exception], ...] = (
    DatabaseConnectionError,
    exceptions.ScopeLocksBusyError,
    exceptions.RedisError,
    exceptions.WebhookSetupUnavailableError,
    exceptions.ExpertHireUnavailableError,
)


def _sent_again(error: BaseException) -> bool:
    """Whether a retrying client sends a call that ended in *error* again: its
    answer was lost, or the request never reached the server or was cut off
    on the way (`httpx.TransportError`); the server lacks the call's route, as
    one on the previous release does mid-rollout (`MissingRouteError`); or the
    server answered to ask again (`ASK_AGAIN_HEADER`). Anything else is the
    call's answer, a 500, a 4xx or a 503 without that header among them, and
    is never sent again."""
    return isinstance(error, (httpx.TransportError, MissingRouteError)) or getattr(
        error, _ASKED_AGAIN, False
    )


@contextmanager
def _marked_if_asked_again(response: httpx.Response) -> Iterator[None]:
    """Mark the error raised inside as one the server answered "ask again",
    for `_sent_again`, when *response* is a 503 with `ASK_AGAIN_HEADER`. Only
    the header marks it: an answer without it is final, whatever its error."""
    try:
        yield
    except Exception as error:
        if response.status_code == 503 and response.headers.get(ASK_AGAIN_HEADER):
            setattr(error, _ASKED_AGAIN, True)
        raise


# What a call can end in when the service didn't answer it as asked: its answer
# lost, a route the service lacks, a failure on the server, a passing condition
# there. A caller with another way to its answer, such as the executor's expert
# check, takes it on these. Wider than what a client sends again (`_sent_again`),
# where a failure the server answered is the call's answer: another way to the
# answer doesn't run the call a second time, so a failed answer is reason enough.
UNANSWERED_CALL_ERRORS: tuple[type[BaseException], ...] = (
    ConnectionError,
    TimeoutError,
    RuntimeError,
    httpx.TransportError,
    HTTPServerError,
    MissingRouteError,
    RequestHTTPServerError,
    exceptions.DatabaseError,
    *ASKED_AGAIN_ERRORS,
)


def _remote_error_class(remote: RemoteCallError) -> type[BaseException] | None:
    return _loaded_backend_error_class(remote.module, remote.type) or (
        EXCEPTION_MAPPING.get(remote.type)
    )


def _loaded_backend_error_class(
    module: str | None, name: str
) -> type[BaseException] | None:
    """Never imports: a class the caller can catch is one it has already loaded."""
    if not module or not module.startswith("backend."):
        return None
    pending: list[type[BaseException]] = [BaseException]
    while pending:
        cls = pending.pop()
        if cls.__module__ == module and cls.__name__ == name:
            return cls
        pending.extend(type.__subclasses__(cls))
    return None


class _BusyAnswerAttempts(stop_base):
    """Stops a call's retries once ``BUSY_ANSWER_ATTEMPTS`` of its attempts
    have ended busy: on a lock a change held (`ScopeLocksBusyError`), or with
    no pooled connection free (`DatabasePoolBusyError`). Each such attempt held
    the server for its whole wait, so asking on and on would keep up the load
    that made it busy."""

    def __init__(self) -> None:
        self.busy = 0

    def __call__(self, retry_state: RetryCallState) -> bool:
        if isinstance(
            _last_error(retry_state),
            (exceptions.ScopeLocksBusyError, DatabasePoolBusyError),
        ):
            self.busy += 1
        return self.busy >= BUSY_ANSWER_ATTEMPTS


class _DeadlinePassed(Exception):
    """An attempt not sent: its call's deadline passed while it waited."""


class _CallDeadline(stop_base):
    """Stops a call's retries, of any error, before an attempt that would start
    more than ``Config.rpc_call_deadline_seconds`` after its first: five
    minutes by default, the time a rollout may take to replace a server that
    lacks the call's route, and that a lost database connection or held locks
    may take to clear. Made for each call, as its first attempt starts
    (`_numbered_per_call`). It stops them before each wait, by the time the
    wait asks for; one that ends later than it asked, past the deadline, sends
    nothing more (`unsent_once_passed`)."""

    def __init__(self) -> None:
        self.started_at = monotonic()
        self.expires_at = self.started_at + config.rpc_call_deadline_seconds
        # The attempts sent, and the error the last of them ended in.
        self.sends = 0
        self.last_error: BaseException | None = None

    def __call__(self, retry_state: RetryCallState) -> bool:
        return monotonic() + retry_state.upcoming_sleep >= self.expires_at

    def unsent_once_passed(
        self, attempt: Callable[..., Any], method: str
    ) -> Callable[..., Any]:
        """*attempt* of *method*, sent only while the deadline hasn't
        passed: a retry its wait carried past it raises `_DeadlinePassed`
        instead, which the call's retry doesn't send again (`_sent_again`).
        It carries *method*'s name, which the retry's warnings give."""
        if inspect.iscoroutinefunction(attempt):

            async def sent_async(*args: Any, **kwargs: Any) -> Any:
                self._sending()
                try:
                    return await attempt(*args, **kwargs)
                except BaseException as error:
                    self.last_error = error
                    raise

            sent_async.__name__ = method
            return sent_async

        def sent_sync(*args: Any, **kwargs: Any) -> Any:
            self._sending()
            try:
                return attempt(*args, **kwargs)
            except BaseException as error:
                self.last_error = error
                raise

        sent_sync.__name__ = method
        return sent_sync

    def _sending(self) -> None:
        if self.sends and monotonic() >= self.expires_at:
            raise _DeadlinePassed()
        self.sends += 1

    def ran_out(self, service: str, method: str) -> BaseException:
        """The error the call's last attempt ended in, once a wait carried
        the call past its deadline, reported as a call that gave up there."""
        error = self.last_error
        if error is None:
            raise RuntimeError("A retry ran out of time with no attempt before it")
        _report_given_up(service, method, self.sends, False, self.started_at, error)
        return error


def _last_error(retry_state: RetryCallState) -> BaseException | None:
    outcome = retry_state.outcome
    return outcome.exception() if outcome is not None else None


def _report_given_up(
    service: str,
    method: str,
    attempts: int,
    at_busy_limit: bool,
    started_at: float,
    error: BaseException | None,
) -> None:
    """A retrying call to *service*'s *method* stopped sending itself again
    after *attempts*, its last error one it sends again for. At its deadline:
    logged as an error with the service, method, attempts and time taken,
    and alerted at most once every ``ALERT_RATE_LIMIT_SECONDS`` for each
    service and method. At its busy limit: logged as a warning, and not
    alerted, since a few busy answers are contention that passes, each
    counted already: on a lock where it was answered
    (`rpc_metrics.BUSY_ANSWERS`), on the pool where it waited out
    (`db_errors.POOL_TIMEOUTS`). Retries stopped for the process's shutdown
    are neither."""
    if is_shutting_down():
        return
    took = monotonic() - started_at
    if at_busy_limit:
        logger.warning(
            f"{service}.{method} gave up at its busy limit after {attempts} "
            f"attempts in {took:.0f} s: {type(error).__name__}: {error}"
        )
        return
    logger.error(
        f"{service}.{method} gave up at its deadline after {attempts} attempts "
        f"in {took:.0f} s: {type(error).__name__}: {error}"
    )
    if alert_due(f"Service call gave up:{service}.{method}"):
        _send_critical_alert(
            f"🚨 CRITICAL: Service call gave up: {service}.{method}\n\n"
            f"{attempts} attempts in {took:.0f} s, ended at its deadline.\n"
            f"Last error: {type(error).__name__}: {str(error)[:100]}\n\n"
            f"Calls to {service} kept failing for that long. Investigate it."
        )


# How `_report_given_up` sends its alert: from a thread of its own, so the call
# that gave up raises at once.
_send_critical_alert = send_critical_alert_in_background


def endpoint_to_sync(
    func: Callable[Concatenate[Any, P], Awaitable[R]],
) -> Callable[Concatenate[Any, P], R]:
    """
    Produce a *typed* stub that **looks** synchronous to the type‑checker.
    """

    def _stub(*args: P.args, **kwargs: P.kwargs) -> R:  # pragma: no cover
        raise RuntimeError("should be intercepted by __getattr__")

    update_wrapper(_stub, func)
    return cast(Callable[Concatenate[Any, P], R], _stub)


@overload
def endpoint_to_async(
    func: Callable[Concatenate[Any, P], Coroutine[Any, Any, R]],
) -> Callable[Concatenate[Any, P], Awaitable[R]]: ...


@overload
def endpoint_to_async(
    func: Callable[Concatenate[Any, P], R],
) -> Callable[Concatenate[Any, P], Awaitable[R]]: ...


def endpoint_to_async(func: Callable[..., Any]) -> Callable[..., Awaitable[Any]]:
    """Typed async stub for a service endpoint.

    The first overload unwraps `Coroutine[Any, Any, R]` (for `async def`
    service methods); the second keeps sync server methods returning `R`.
    Both resolve to `Awaitable[R]` on the client.
    """

    async def _stub(*args: Any, **kwargs: Any) -> Any:  # pragma: no cover
        raise RuntimeError("should be intercepted by __getattr__")

    update_wrapper(_stub, func)
    return _stub
