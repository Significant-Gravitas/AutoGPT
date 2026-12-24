import asyncio
import logging
import re
from collections.abc import Awaitable, Callable
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any
from urllib.parse import quote, urlsplit

import httpx
from pydantic import BaseModel, Field, SecretStr
from replicate.helpers import FileOutput

from backend.api.features.store.exceptions import VirusDetectedError
from backend.data.execution import ExecutionContext
from backend.util.file import store_media_file
from backend.util.type import MediaFileType
from backend.util.virus_scanner import LIMITS_EXCEEDED

logger = logging.getLogger(__name__)

ReplicateOutputs = FileOutput | list[FileOutput] | list[str] | str | list[dict]

REPLICATE_API = "https://api.replicate.com/v1"
_REQUEST_TIMEOUT_SECONDS = 30
_CANCEL_TIMEOUT_SECONDS = 10
_POLL_SECONDS = 0.5
_RUNNING_STATUSES = ("starting", "processing")
# GET requests (the polls and the model lookup) that meet one of these, or a
# connection error, are sent again, after the wait Retry-After names or a
# backoff. Creating a prediction is a POST and is never retried: a second one
# would be billed.
_RETRY_STATUS_CODES = (429, 500, 502, 503, 504)
_RETRY_MAX_ATTEMPTS = 5
_RETRY_BACKOFF_SECONDS = 0.5
_RETRY_MAX_WAIT_SECONDS = 30
# Where Replicate serves its own files. Models it runs through a partner give
# files on other hosts, so this can't be the only test.
_FILE_HOST = "replicate.delivery"
_SCHEMA_TIMEOUT_SECONDS = 10
# Otto's run of a block ends, with nothing to show, after MAX_TOOL_WAIT_SECONDS:
# leave the model most of that.
_SAVE_TIMEOUT_SECONDS = 60
_MODEL_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*")
_VERSION = re.compile(r"[A-Za-z0-9]+")


class ReplicateModelNotRunnableError(ValueError):
    """The block can't run this model or version, so no prediction was made."""


class ReplicateFileInputError(ValueError):
    """The files can't go to the model's input the way they were given."""


class ReplicateAPIError(RuntimeError):
    """Replicate's API answered with an error status."""

    def __init__(self, status: int, detail: str):
        self.status = status
        self.detail = detail
        super().__init__(f"Replicate API error {status}: {detail}")


class ReplicatePredictionError(RuntimeError):
    """The prediction ended without succeeding (failed or canceled)."""

    def __init__(self, status: str, error: Any):
        self.status = status
        self.error = error
        if status == "canceled":
            message = "Replicate prediction was canceled"
        else:
            message = f"Replicate prediction {status}: {error or 'unknown error'}"
        super().__init__(message)


class FinishedPrediction(BaseModel):
    id: str
    # The output as Replicate sent it (URLs are plain strings).
    output: Any = None
    metrics: dict[str, Any] = Field(default_factory=dict)


async def runnable_version(
    api_key: SecretStr, model_name: str, version: str | None, *, allow_official: bool
) -> str | None:
    """Check the block may run this model, and return the version to run.

    Unless ``allow_official``, a model runs only if it is a community model,
    which Replicate bills by run time.
    """
    _require_model_name(model_name)
    if allow_official and not version:
        return None
    headers = {"Authorization": f"Bearer {api_key.get_secret_value()}"}
    async with _client(headers) as http:
        if not version:
            model = await _require_community_model(http, model_name)
            return _latest_version_id(model, model_name)
        await _require_version_of(http, model_name, version)
        if not allow_official:
            await _require_community_model(http, model_name)
        return version


async def run_prediction(
    api_key: SecretStr,
    model_name: str,
    model_inputs: dict,
    *,
    version: str | None = None,
) -> FinishedPrediction:
    """Run a Replicate model and wait for its result, over plain HTTP.

    Not the replicate SDK: for official models Replicate answers a new
    prediction with ``"version": null``, which replicate 1.x can't parse
    (the prediction would start, and be billed, but the call would fail).

    A pinned ``version`` runs through ``/v1/predictions``. Without one the
    model-level endpoint runs the model; it only serves official models and
    answers 404 for community models, so on a 404 we run the model's latest
    published version instead.

    If we stop waiting before the prediction finishes (an error, a timeout or
    a cancelled task), the prediction is cancelled so it is not billed on.
    A cancel that lands while the create request is still in flight can't
    stop the prediction: we never learn its id.
    """
    headers = {"Authorization": f"Bearer {api_key.get_secret_value()}"}
    async with _client(headers) as http:
        prediction = await _create(http, model_name, model_inputs, version)
        prediction_id = prediction.get("id")
        if not isinstance(prediction_id, str) or not prediction_id:
            raise RuntimeError(
                f"Replicate sent no prediction id: {_shorten(repr(prediction))}"
            )
        try:
            while prediction.get("status") in _RUNNING_STATUSES:
                await asyncio.sleep(_POLL_SECONDS)
                prediction = await _request_json(
                    http, "GET", f"/predictions/{prediction_id}"
                )
            status = prediction.get("status")
            if status != "succeeded":
                raise ReplicatePredictionError(str(status), prediction.get("error"))
            return FinishedPrediction(
                id=prediction_id,
                output=prediction.get("output"),
                metrics=prediction.get("metrics") or {},
            )
        finally:
            if prediction.get("status") in _RUNNING_STATUSES:
                await _send_cancel_shielded(headers, prediction_id)


async def _create(
    http: httpx.AsyncClient, model_name: str, model_inputs: dict, version: str | None
) -> dict:
    if version:
        # The name isn't sent: the version hash alone picks the model.
        return await _request_json(
            http,
            "POST",
            "/predictions",
            json={"version": version, "input": model_inputs},
        )
    _require_model_name(model_name)
    try:
        return await _request_json(
            http,
            "POST",
            f"/models/{model_name}/predictions",
            json={"input": model_inputs},
        )
    except ReplicateAPIError as e:
        if e.status != 404:
            raise
    latest = await _resolve_latest_version(http, model_name)
    return await _request_json(
        http, "POST", "/predictions", json={"version": latest, "input": model_inputs}
    )


async def _resolve_latest_version(http: httpx.AsyncClient, model_name: str) -> str:
    return _latest_version_id(await _get_model(http, model_name), model_name)


def _require_model_name(model_name: str) -> None:
    if not _MODEL_NAME.fullmatch(model_name):
        raise ReplicateModelNotRunnableError(
            f"Replicate model '{model_name}' is not a model name. Use "
            "'owner/model-name', as shown on the model's page on Replicate."
        )


async def _require_community_model(http: httpx.AsyncClient, model_name: str) -> dict:
    model = await _get_model(http, model_name)
    is_official = model.get("is_official")
    if not isinstance(is_official, bool):
        raise RuntimeError(
            f"Replicate returned an unexpected listing for model '{model_name}'"
        )
    if is_official:
        raise ReplicateModelNotRunnableError(
            f"Replicate model '{model_name}' is an official model with its own "
            "price, and the Replicate block can't run it yet. Use another model, "
            "or a block made for this one."
        )
    return model


async def _require_version_of(
    http: httpx.AsyncClient, model_name: str, version: str
) -> None:
    """Replicate runs a version by its hash alone, so check it is the named model's."""
    if not _VERSION.fullmatch(version):
        raise ReplicateModelNotRunnableError(
            f"Version '{version}' is not a Replicate version hash."
        )
    try:
        await _request_json(http, "GET", f"/models/{model_name}/versions/{version}")
    except ReplicateAPIError as e:
        if e.status != 404:
            raise
        raise ReplicateModelNotRunnableError(
            f"Version '{version}' was not found for Replicate model "
            f"'{model_name}'. Leave 'version' empty to run the model's latest "
            "version."
        ) from e


async def _get_model(http: httpx.AsyncClient, model_name: str) -> dict:
    try:
        return await _request_json(http, "GET", f"/models/{model_name}")
    except ReplicateAPIError as e:
        if e.status != 404:
            raise
        raise ReplicateModelNotRunnableError(
            f"Replicate model '{model_name}' was not found. Check that the name "
            "is 'owner/model-name' and that your API key can access it."
        ) from e


def _latest_version_id(model: dict, model_name: str) -> str:
    latest_version = model.get("latest_version")
    if not isinstance(latest_version, dict) or not latest_version.get("id"):
        raise ReplicateModelNotRunnableError(
            f"Replicate model '{model_name}' has no published version to run. "
            "Set 'version' to a version hash from the model's Versions tab on "
            "Replicate."
        )
    return str(latest_version["id"])


async def _request_json(
    http: httpx.AsyncClient, method: str, path: str, *, json: dict | None = None
) -> dict:
    response = await _send(http, method, path, json=json)
    if response.is_error:
        raise ReplicateAPIError(response.status_code, _error_detail(response))
    try:
        body = response.json()
    except ValueError as e:
        raise RuntimeError(f"Replicate sent no JSON ({response.status_code})") from e
    if not isinstance(body, dict):
        raise RuntimeError(f"Unexpected answer from Replicate: {_shorten(repr(body))}")
    return body


async def _send(
    http: httpx.AsyncClient, method: str, path: str, *, json: dict | None = None
) -> httpx.Response:
    """Send one request. A GET that meets a connection error or a status in
    ``_RETRY_STATUS_CODES`` is sent again, up to ``_RETRY_MAX_ATTEMPTS`` times
    in all. A POST is sent once: a second create would start a second
    prediction."""
    url = f"{REPLICATE_API}{path}"
    retries_left = _RETRY_MAX_ATTEMPTS - 1 if method == "GET" else 0
    attempt = 1
    while True:
        try:
            response = await http.request(method, url, json=json)
        except httpx.TransportError:
            if retries_left < 1:
                raise
            wait = _retry_wait(attempt, None)
        else:
            if retries_left < 1 or response.status_code not in _RETRY_STATUS_CODES:
                return response
            wait = _retry_wait(attempt, response.headers.get("Retry-After"))
            await response.aclose()
        logger.debug("Retrying Replicate %s %s in %.1fs", method, path, wait)
        await asyncio.sleep(wait)
        attempt += 1
        retries_left -= 1


def _retry_wait(attempt: int, retry_after: str | None) -> float:
    """Seconds to wait before sending a GET again: what Retry-After names (in
    seconds or as a date), else a backoff that doubles each attempt. Never
    more than ``_RETRY_MAX_WAIT_SECONDS``."""
    wait = _RETRY_BACKOFF_SECONDS * 2 ** (attempt - 1)
    retry_after = (retry_after or "").strip()
    if retry_after.isdigit():
        wait = float(retry_after)
    elif retry_after:
        try:
            until = parsedate_to_datetime(retry_after)
            wait = (until - datetime.now(timezone.utc)).total_seconds()
        except (TypeError, ValueError):
            pass
    return max(0.0, min(wait, _RETRY_MAX_WAIT_SECONDS))


def _error_detail(response: httpx.Response) -> str:
    try:
        body = response.json()
    except ValueError:
        return _shorten(response.text or response.reason_phrase)
    if isinstance(body, dict):
        return _shorten(str(body.get("detail") or body.get("title") or body))
    return _shorten(str(body))


def _shorten(text: str) -> str:
    """Keep error messages short: Replicate echoes inputs, which can hold
    uploaded files as data URIs of several MB."""
    limit = 500
    return text if len(text) <= limit else f"{text[:limit]}…"


def _client(headers: dict[str, str]) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        transport=_transport(), headers=headers, timeout=_REQUEST_TIMEOUT_SECONDS
    )


def _transport() -> httpx.AsyncBaseTransport:
    return httpx.AsyncHTTPTransport()


# Cancel requests still running after their caller was cancelled again.
_pending_cancels: set[asyncio.Task] = set()


async def _send_cancel_shielded(headers: dict[str, str], prediction_id: str) -> None:
    """Cancel the prediction. Shielded, so a caller that is cancelled again
    while it waits still sends the request."""
    task = asyncio.ensure_future(_cancel(headers, prediction_id))
    _pending_cancels.add(task)
    task.add_done_callback(_pending_cancels.discard)
    await asyncio.shield(task)


async def _cancel(headers: dict[str, str], prediction_id: str) -> None:
    try:
        async with asyncio.timeout(_CANCEL_TIMEOUT_SECONDS):
            async with _client(headers) as http:
                await _request_json(
                    http, "POST", f"/predictions/{prediction_id}/cancel"
                )
    except Exception:
        logger.warning(
            "Could not cancel Replicate prediction %s", prediction_id, exc_info=True
        )


async def model_makes_files(
    api_key: SecretStr, model_name: str, version: str | None = None
) -> bool:
    """Whether the model's output is files, going by the schema Replicate
    publishes for it: a file is a string of the format "uri", and text a
    string without one. If we can't find out, we take it to be files, as
    Replicate's own client does with any link a model gives."""
    try:
        schemas = await _published_schemas(api_key, model_name, version)
        if not isinstance(schemas["Output"], dict):
            raise ValueError("the model has no output schema")
        return _has_file(schemas, schemas["Output"])
    except Exception:
        logger.warning(
            f"Could not read the output schema of Replicate model "
            f"{_shorten(model_name)}",
            exc_info=True,
        )
        return True


async def files_go_as_list(
    api_key: SecretStr, model_name: str, version: str | None, field: str, count: int
) -> bool:
    """Whether ``count`` files go to the model's input ``field`` as a list:
    yes if the input schema Replicate publishes for the version that runs
    makes it an array, no if it gives it another type.

    Several files for a one-file input, or an input the model doesn't have,
    raise ``ReplicateFileInputError`` instead of a 422 or files the model
    ignores. If the schema can't be read or gives no type, several files go
    as a list and one as a value.
    """
    try:
        schemas = await _published_schemas(api_key, model_name, version)
        model_input = schemas["Input"]
        fields = model_input["properties"]
        if not isinstance(fields, dict):
            raise ValueError("the input schema lists no inputs")
    except Exception:
        logger.warning(
            f"Could not read the input schema of Replicate model "
            f"{_shorten(model_name)}",
            exc_info=True,
        )
        return count > 1
    if field not in fields and not model_input.get("additionalProperties"):
        raise _no_such_input(model_name, field, schemas, fields)
    types = _types(schemas, fields.get(field))
    if "array" in types:
        return True
    if not types:
        logger.warning(
            f"Replicate model {_shorten(model_name)} gives no type for its "
            f"input {_shorten(field)}"
        )
        return count > 1
    if count > 1:
        raise ReplicateFileInputError(
            f"Replicate model '{model_name}' takes one file in '{field}', but "
            f"{count} files were given. Pass one file."
        )
    return False


async def _published_schemas(
    api_key: SecretStr, model_name: str, version: str | None
) -> dict:
    """The schemas Replicate publishes for the version of a model that runs:
    the pinned one, else the latest. A hash after a colon in the name pins
    the version too, as the block's run reads it. "Input" is the schema its
    inputs follow, and "Output" the one its output follows.

    An official model's listing can name an older version than the one it
    serves, with other inputs. Asked for the listed version, Replicate
    answers with the one it serves.
    """
    model_name, _, version = (
        f"{model_name}:{version}" if version else model_name
    ).partition(":")
    if not _MODEL_NAME.fullmatch(model_name):
        raise ValueError("not a model name")
    headers = {"Authorization": f"Bearer {api_key.get_secret_value()}"}
    path = f"/models/{model_name}"
    async with asyncio.timeout(_SCHEMA_TIMEOUT_SECONDS):
        async with _client(headers) as http:
            if version:
                published = await _request_json(
                    http, "GET", f"{path}/versions/{quote(version, safe='')}"
                )
            else:
                model = await _request_json(http, "GET", path)
                published = model["latest_version"]
                # Only a community model is sure to run the version its
                # listing names.
                if model.get("is_official") is not False:
                    served = quote(str(published["id"]), safe="")
                    published = await _request_json(
                        http, "GET", f"{path}/versions/{served}"
                    )
    return published["openapi_schema"]["components"]["schemas"]


def _no_such_input(
    model_name: str, field: str, schemas: dict, fields: dict
) -> ReplicateFileInputError:
    for_files = [name for name, schema in fields.items() if _has_file(schemas, schema)]
    if not for_files:
        return ReplicateFileInputError(
            f"Replicate model '{model_name}' has no input named '{field}', and "
            "its schema marks none of its inputs as a file."
        )
    return ReplicateFileInputError(
        f"Replicate model '{model_name}' has no input named '{field}'. Its "
        f"inputs for files are: {_shorten(', '.join(for_files))}. Set "
        "'file_input_field' to one of them."
    )


def _types(schemas: dict, schema: Any) -> set[str]:
    """The types an input's schema allows, through ``$ref``, ``allOf``,
    ``anyOf`` and ``oneOf``, each reference read once."""
    types: set[str] = set()
    unread: list[Any] = [schema]
    followed: set[str] = set()
    while unread:
        schema = unread.pop()
        if not isinstance(schema, dict):
            continue
        declared = schema.get("type")
        types.update(
            name
            for name in (declared if isinstance(declared, list) else [declared])
            if isinstance(name, str)
        )
        unread.extend(
            option
            for key in ("allOf", "anyOf", "oneOf")
            if isinstance(schema.get(key), list)
            for option in schema[key]
        )
        ref = schema.get("$ref")
        if isinstance(ref, str) and ref not in followed:
            followed.add(ref)
            unread.append(schemas.get(ref.rpartition("/")[2]))
    return types


def _has_file(schemas: dict, schema: Any) -> bool:
    """Whether a file is anywhere in ``schema``, or in the schemas it refers
    to, each read once."""
    unread: list[Any] = [schema]
    followed: set[str] = set()
    while unread:
        schema = unread.pop()
        if isinstance(schema, list):
            unread.extend(schema)
        if not isinstance(schema, dict):
            continue
        if schema.get("format") == "uri":
            return True
        unread.extend(schema.values())
        ref = schema.get("$ref")
        if isinstance(ref, str) and ref not in followed:
            followed.add(ref)
            unread.append(schemas.get(ref.rpartition("/")[2]))
    return False


async def save_output_files(
    output: Any,
    execution_context: ExecutionContext,
    *,
    makes_files: Callable[[], Awaitable[bool]] | None = None,
) -> list[MediaFileType]:
    """Save the files in a prediction's output to the user's workspace, since
    Replicate soon deletes its own copies.

    A link in the output is a file if the model makes files. A caller that
    runs any model passes ``makes_files`` to find that out: a text model can
    answer with a link too. It isn't asked about links we know are files.

    The prediction is already paid for by now, and the block still gives
    Replicate's URLs, so a file that can't be saved is left out rather than
    failing the run. Only a file the virus scanner flags fails it.
    """
    saved: list[MediaFileType] = []
    if not execution_context.workspace_id:
        return saved
    try:
        async with asyncio.timeout(_SAVE_TIMEOUT_SECONDS):
            for url in await _file_urls(output, makes_files):
                try:
                    file = await store_media_file(
                        file=MediaFileType(url),
                        execution_context=execution_context,
                        return_format="for_block_output",
                    )
                except VirusDetectedError as e:
                    if e.threat_name.startswith(LIMITS_EXCEEDED):
                        logger.warning(f"Could not save a Replicate file: {e}")
                        continue
                    raise ValueError(str(e)) from e
                except Exception as e:
                    # Only the host and the kind of error: the error, and the
                    # ones it was raised from, carry the link and its signature.
                    status = getattr(e, "status_code", None)
                    error = (
                        f"{type(e).__name__} {status}" if status else type(e).__name__
                    )
                    logger.warning(
                        f"Could not save a Replicate file from {_link_host(url)}: "
                        f"{error}"
                    )
                    continue
                saved.append(file)
    except TimeoutError:
        logger.warning(f"Saving Replicate files took over {_SAVE_TIMEOUT_SECONDS}s")
    return saved


async def _file_urls(
    output: Any, makes_files: Callable[[], Awaitable[bool]] | None
) -> list[str]:
    hosts = _links(output)
    unknown = {url: host for url, host in hosts.items() if not _is_file_host(host)}
    if makes_files and unknown and not await makes_files():
        # Only the hosts: a link can carry a signature.
        hosts_skipped = ", ".join(sorted(set(unknown.values())))
        logger.warning(
            f"Not saving links on {hosts_skipped}: "
            "the Replicate model declares no files"
        )
        return [url for url in hosts if url not in unknown]
    return list(hosts)


def _links(output: Any) -> dict[str, str]:
    """The links in a prediction's output (text, JSON, one file or a list of
    files) that stand on their own, not within text, and their hosts."""
    if isinstance(output, str):
        host = _link_host(output)
        return {output: host} if host else {}
    if isinstance(output, dict):
        output = list(output.values())
    if not isinstance(output, list):
        return {}
    return {url: host for item in output for url, host in _links(item).items()}


def _link_host(text: str) -> str | None:
    if not text.startswith("https://") or any(c.isspace() for c in text):
        return None
    try:
        return urlsplit(text).hostname
    except ValueError:
        return None


def _is_file_host(host: str) -> bool:
    return host == _FILE_HOST or host.endswith(f".{_FILE_HOST}")


def extract_result(output: ReplicateOutputs) -> str:
    result = (
        "Unable to process result. Please contact us with the models and inputs used"
    )
    # Check if output is a list or a string and extract accordingly; otherwise, assign a default message
    if isinstance(output, list) and len(output) > 0:
        # we could use something like all(output, FileOutput) but it will be slower so we just type ignore
        if isinstance(output[0], FileOutput):
            result = output[0].url  # If output is a list, get the first element
        elif isinstance(output[0], str):
            result = "".join(
                output  # type: ignore we're already not a file output here
            )  # type:ignore If output is a list and a str, join the elements the first element. Happens if its text
        elif isinstance(output[0], dict):
            result = str(output[0])
        else:
            logger.error(
                "Replicate generated a new output type that's not a file output or a str in a replicate block"
            )
    elif isinstance(output, FileOutput):
        result = output.url  # If output is a FileOutput, use the url
    elif isinstance(output, str):
        result = output  # If output is a string (for some reason due to their janky type hinting), use it directly
    else:
        result = "No output received"  # Fallback message if output is not as expected
        logger.error(
            "We somehow didn't get an output from a replicate block. This is almost certainly an error"
        )

    return result
