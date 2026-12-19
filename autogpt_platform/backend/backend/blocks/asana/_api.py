"""Client for the Asana REST API (https://developers.asana.com/reference)."""

import re
from collections.abc import Callable
from typing import Annotated, Any, TypeVar

from pydantic import BeforeValidator, ValidationError

from backend.blocks.asana._config import AsanaCredentials
from backend.sdk import BaseModel, Field, Requests
from backend.util.request import HTTPClientError, HTTPServerError
from backend.util.url_redaction import mask_known, redact_urls_in_text

API_URL = "https://app.asana.com/api/1.0"
TOKEN_PAGE = "https://app.asana.com/0/my-apps"
# Throttling and 5xx are retried; without a cap a sustained one never ends.
MAX_ATTEMPTS = 3
PAGE_SIZE = 100  # The most Asana returns per page.
# Bounds one listing even if Asana keeps sending pages it filtered empty.
MAX_PAGES = 50
TASK_FIELDS = (
    "name,notes,completed,completed_at,assignee.name,due_on,due_at,"
    "projects.name,parent.name,permalink_url,modified_at"
)

Item = TypeVar("Item", bound=BaseModel)
_GID = re.compile(r"[0-9]+")


def _empty_if_null(value: Any) -> Any:
    return "" if value is None else value


# Asana's schema marks these fields non-nullable, but one null in a reply
# would otherwise fail a whole listing: it reads as empty instead.
Text = Annotated[str, BeforeValidator(_empty_if_null)]


class AsanaError(HTTPClientError, ValueError):
    """A 4xx from Asana, worded for the user. Keeps the shared HTTP error
    contract (and its status) so a rejected token still gets the reconnect
    card, and is a ValueError so the block reports it as the user's to fix
    (a missing item, a paid-plan feature), not as a platform fault."""


class AsanaRef(BaseModel):
    """A compact Asana object: a user, project or parent task."""

    gid: str
    name: Text = ""


class AsanaUser(BaseModel):
    gid: str
    name: Text = ""
    email: Text = ""


class AsanaWorkspace(BaseModel):
    gid: str
    name: Text = ""
    is_organization: bool = False


class AsanaProject(BaseModel):
    gid: str
    name: Text = ""
    archived: bool = False
    permalink_url: Text = ""


class AsanaSection(BaseModel):
    gid: str
    name: Text = ""


class AsanaTask(BaseModel):
    gid: str
    name: Text = ""
    notes: Text = ""
    completed: bool = False
    completed_at: str | None = None
    assignee: AsanaRef | None = None
    due_on: str | None = None
    due_at: str | None = None
    projects: list[AsanaRef] = Field(default_factory=list)
    parent: AsanaRef | None = None
    permalink_url: Text = ""
    modified_at: str | None = None


class AsanaComment(BaseModel):
    gid: str
    text: Text = ""
    created_at: str | None = None
    created_by: AsanaRef | None = None


class AsanaClient:
    def __init__(self, credentials: AsanaCredentials):
        self._auth = credentials.auth_header()
        # Masked by value in any error text Asana sends back.
        self._token = self._auth.removeprefix("Bearer ")
        self._requests = Requests(
            raise_for_status=False, retry_max_attempts=MAX_ATTEMPTS
        )
        # Creating a task, subtask or comment goes out once: a 5xx after Asana
        # already made it would otherwise make a second one.
        self._once = Requests(raise_for_status=False, retry_max_attempts=1)

    async def list_workspaces(self, limit: int) -> list[AsanaWorkspace]:
        return await self._list(
            "/workspaces",
            AsanaWorkspace,
            limit,
            {"opt_fields": "name,is_organization"},
        )

    async def list_users(self, workspace_id: str, limit: int) -> list[AsanaUser]:
        # This endpoint documents no page size; it returns up to 2,000 users.
        return await self._list(
            f"/workspaces/{checked_gid(workspace_id)}/users",
            AsanaUser,
            limit,
            {"opt_fields": "name,email"},
            sized_pages=False,
        )

    async def list_projects(
        self, workspace_id: str, include_archived: bool, limit: int
    ) -> list[AsanaProject]:
        params = {"opt_fields": "name,archived,permalink_url"}
        if not include_archived:
            params["archived"] = "false"
        return await self._list(
            f"/workspaces/{checked_gid(workspace_id)}/projects",
            AsanaProject,
            limit,
            params,
        )

    async def list_sections(self, project_id: str, limit: int) -> list[AsanaSection]:
        return await self._list(
            f"/projects/{checked_gid(project_id)}/sections",
            AsanaSection,
            limit,
            {"opt_fields": "name"},
        )

    async def list_tasks(
        self,
        *,
        project_id: str = "",
        section_id: str = "",
        assignee: str = "",
        workspace_id: str = "",
        include_completed: bool,
        limit: int,
    ) -> list[AsanaTask]:
        if assignee and (section_id or project_id):
            # A section's or project's task list has no assignee filter.
            raise ValueError(
                "List Tasks reads a section, a project or a person's tasks, one at a "
                "time. Leave out the assignee, or use Search Tasks to find a person's "
                "tasks in a project."
            )
        params = {"opt_fields": TASK_FIELDS}
        if not include_completed:
            # "Incomplete, or completed since now". Asana still returns a task
            # completed in the last second or so, marked completed: drop those.
            params["completed_since"] = "now"
        if section_id:
            path = f"/sections/{checked_gid(section_id)}/tasks"
        elif project_id:
            path = f"/projects/{checked_gid(project_id)}/tasks"
        else:
            path = "/tasks"
            params |= {"assignee": assignee, "workspace": workspace_id}
        keep = None if include_completed else _is_open
        return await self._list(path, AsanaTask, limit, params, keep=keep)

    async def search_tasks(
        self, workspace_id: str, filters: dict[str, str], limit: int
    ) -> list[AsanaTask]:
        """Asana's task search, which only premium workspaces may call."""
        body = await self._request(
            "GET",
            f"/workspaces/{checked_gid(workspace_id)}/tasks/search",
            params={**filters, "opt_fields": TASK_FIELDS, "limit": str(limit)},
        )
        return _items(body, AsanaTask)

    async def list_subtasks(self, task_id: str, limit: int) -> list[AsanaTask]:
        return await self._list(
            f"/tasks/{checked_gid(task_id)}/subtasks",
            AsanaTask,
            limit,
            {"opt_fields": TASK_FIELDS},
        )

    async def get_task(self, task_id: str) -> AsanaTask:
        body = await self._request(
            "GET", f"/tasks/{checked_gid(task_id)}", params={"opt_fields": TASK_FIELDS}
        )
        return _item(body, AsanaTask)

    async def create_task(self, fields: dict[str, Any]) -> AsanaTask:
        body = await self._request(
            "POST",
            "/tasks",
            params={"opt_fields": TASK_FIELDS},
            data=fields,
            once=True,
        )
        return _item(body, AsanaTask)

    async def create_subtask(self, parent_id: str, fields: dict[str, Any]) -> AsanaTask:
        body = await self._request(
            "POST",
            f"/tasks/{checked_gid(parent_id)}/subtasks",
            params={"opt_fields": TASK_FIELDS},
            data=fields,
            once=True,
        )
        return _item(body, AsanaTask)

    async def update_task(self, task_id: str, fields: dict[str, Any]) -> AsanaTask:
        # Retried: setting the same fields twice leaves the same task.
        body = await self._request(
            "PUT",
            f"/tasks/{checked_gid(task_id)}",
            params={"opt_fields": TASK_FIELDS},
            data=fields,
        )
        return _item(body, AsanaTask)

    async def add_comment(self, task_id: str, text: str) -> AsanaComment:
        body = await self._request(
            "POST",
            f"/tasks/{checked_gid(task_id)}/stories",
            params={"opt_fields": "text,created_at,created_by.name"},
            data={"text": text},
            once=True,
        )
        return _item(body, AsanaComment)

    async def add_task_to_section(self, section_id: str, task_id: str) -> None:
        # Retried: a second add leaves the task in the same section.
        await self._request(
            "POST",
            f"/sections/{checked_gid(section_id)}/addTask",
            data={"task": task_id},
        )

    async def _list(
        self,
        path: str,
        model: type[Item],
        limit: int,
        params: dict[str, str],
        *,
        sized_pages: bool = True,
        keep: Callable[[Item], bool] | None = None,
    ) -> list[Item]:
        items: list[Item] = []
        offset: dict[str, str] = {}
        seen: set[str] = set()
        for _ in range(MAX_PAGES):
            page_params = {**params, **offset}
            if sized_pages:
                page_params["limit"] = str(min(PAGE_SIZE, limit - len(items)))
            page = _Page.model_validate(
                await self._request("GET", path, params=page_params)
            )
            listed = (model.model_validate(item) for item in page.data)
            items.extend(item for item in listed if keep is None or keep(item))
            # Stop on an empty page even if Asana still sends a next_page, and
            # on an offset it already sent: a page filtered to nothing adds no
            # items, so only these end a list that never fills.
            next_page = page.next_page
            if not page.data or len(items) >= limit or next_page is None:
                break
            if next_page.offset in seen:
                break
            seen.add(next_page.offset)
            offset = {"offset": next_page.offset}
        return items[:limit]

    async def _request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, str] | None = None,
        data: dict[str, Any] | None = None,
        once: bool = False,
    ) -> Any:
        transport = self._once if once else self._requests
        response = await transport.request(
            method,
            f"{API_URL}{path}",
            headers={"Authorization": self._auth, "Accept": "application/json"},
            json={"data": data} if data is not None else None,
            params=params,
        )
        if response.ok:
            return response.json() if response.content else None
        message = _error_message(response.status, response.content, self._token)
        if response.status >= 500:
            raise HTTPServerError(message, response.status)
        raise AsanaError(message, response.status)


def _is_open(task: AsanaTask) -> bool:
    return not task.completed


def checked_gid(value: str) -> str:
    """An ID from block input, checked before it goes into a URL path."""
    if not _GID.fullmatch(value):
        raise ValueError(f"Asana IDs are digits only, so {value[:40]!r} is not one.")
    return value


def _item(body: Any, model: type[Item]) -> Item:
    return model.model_validate(_One.model_validate(body).data)


def _items(body: Any, model: type[Item]) -> list[Item]:
    return [model.model_validate(item) for item in _Page.model_validate(body).data]


def _error_message(status: int, body: bytes, token: str) -> str:
    detail = _detail(body, token)
    if status == 401:
        return (
            "Asana did not accept this connection. Make a new personal access "
            f"token at {TOKEN_PAGE}, or sign in to Asana again."
        )
    if status == 402:
        return f"This needs a paid Asana plan. {detail}".strip()
    if status == 403:
        return f"This Asana connection is not allowed to do that. {detail}".strip()
    if status == 404:
        return (
            "Asana has no such item, or this connection cannot see it. "
            f"{detail}".strip()
        )
    if status == 429:
        return "Asana is rate limiting requests. Try again in a minute."
    return f"Asana error {status}: {detail}" if detail else f"Asana error {status}"


def _detail(body: bytes, token: str) -> str:
    """The reasons Asana gave, from its ``errors`` list. Error text reaches
    block errors and logs, so a body that is not Asana's error JSON is not
    quoted, and a URL's credentials and the connection's token are masked."""
    try:
        error = _ErrorBody.model_validate_json(body)
    except ValidationError:
        return ""
    reasons = " ".join(item.message for item in error.errors if item.message)
    return mask_known(redact_urls_in_text(reasons), [token])[:300]


class _ErrorItem(BaseModel):
    message: str = ""


class _ErrorBody(BaseModel):
    errors: list[_ErrorItem] = Field(default_factory=list)


# Asana wraps every reply in ``data``; parsing the envelope makes a malformed
# reply a validation error rather than a KeyError.
class _One(BaseModel):
    data: dict[str, Any]


class _NextPage(BaseModel):
    offset: str


class _Page(BaseModel):
    data: list[dict[str, Any]]
    next_page: _NextPage | None = None
