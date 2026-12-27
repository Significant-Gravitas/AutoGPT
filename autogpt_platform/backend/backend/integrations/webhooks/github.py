import hashlib
import hmac
import logging

from fastapi import HTTPException, Request
from strenum import StrEnum

from backend.data import integrations
from backend.data.model import Credentials
from backend.integrations.providers import ProviderName
from backend.util.exceptions import NotAuthorizedError, NotFoundError
from backend.util.request import Requests, Response
from backend.util.url_redaction import mask_credential

from ._base import BaseWebhooksManager
from .cleanup import WebhookCleanup

logger = logging.getLogger(__name__)


class GithubWebhookType(StrEnum):
    REPO = "repo"


class GithubWebhooksManager(BaseWebhooksManager):
    PROVIDER_NAME = ProviderName.GITHUB

    WebhookType = GithubWebhookType

    GITHUB_API_URL = "https://api.github.com"
    GITHUB_API_DEFAULT_HEADERS = {"Accept": "application/vnd.github.v3+json"}

    @classmethod
    async def verify_signature(
        cls,
        webhook: integrations.Webhook,
        request: Request,
    ) -> None:
        if not (signature_header := request.headers.get("X-Hub-Signature-256")):
            raise HTTPException(
                status_code=403, detail="X-Hub-Signature-256 header is missing!"
            )

        payload_body = await request.body()
        hash_object = hmac.new(
            webhook.secret.encode("utf-8"), msg=payload_body, digestmod=hashlib.sha256
        )
        expected_signature = "sha256=" + hash_object.hexdigest()

        if not hmac.compare_digest(expected_signature, signature_header):
            raise HTTPException(
                status_code=403, detail="Request signatures didn't match!"
            )

    @classmethod
    async def validate_payload(
        cls,
        webhook: integrations.Webhook,
        request: Request,
        credentials: Credentials | None,
    ) -> tuple[dict, str]:
        if not (event_type := request.headers.get("X-GitHub-Event")):
            raise HTTPException(
                status_code=400, detail="X-GitHub-Event header is missing!"
            )

        payload = await request.json()
        if action := payload.get("action"):
            event_type += f".{action}"

        return payload, event_type

    async def trigger_ping(
        self, webhook: integrations.Webhook, credentials: Credentials | None
    ) -> None:
        if not credentials:
            raise ValueError("Credentials are required but were not passed")

        headers = {
            **self.GITHUB_API_DEFAULT_HEADERS,
            "Authorization": credentials.auth_header(),
        }

        repo, github_hook_id = webhook.resource, webhook.provider_webhook_id
        ping_url = f"{self.GITHUB_API_URL}/repos/{repo}/hooks/{github_hook_id}/pings"

        response = await Requests().post(ping_url, headers=headers)

        if response.status != 204:
            error_msg = extract_github_error_msg(response)
            raise ValueError(f"Failed to ping GitHub webhook: {error_msg}")

    async def _register_webhook(
        self,
        credentials: Credentials,
        webhook_type: GithubWebhookType,
        resource: str,
        events: list[str],
        ingress_url: str,
        secret: str,
    ) -> tuple[str, dict]:
        if webhook_type == self.WebhookType.REPO and resource.count("/") > 1:
            raise ValueError("Invalid repo format: expected 'owner/repo'")

        # Extract main event, e.g. `pull_request.opened` -> `pull_request`
        github_events = list({event.split(".")[0] for event in events})

        headers = {
            **self.GITHUB_API_DEFAULT_HEADERS,
            "Authorization": credentials.auth_header(),
        }
        webhook_data = {
            "name": "web",
            "active": True,
            "events": github_events,
            "config": {
                "url": ingress_url,
                "content_type": "json",
                "insecure_ssl": "0",
                "secret": secret,
            },
        }

        response = await Requests(raise_for_status=False).post(
            f"{self.GITHUB_API_URL}/repos/{resource}/hooks",
            headers=headers,
            json=webhook_data,
        )

        if response.status != 201:
            error_msg = extract_github_error_msg(response)
            if response.status == 404:
                raise NotFoundError(
                    f"GitHub repository '{resource}' was not found, or the "
                    "selected account doesn't have access to it: "
                    f"{error_msg}"
                )
            if response.status in (401, 403):
                raise NotAuthorizedError(
                    "The selected GitHub account isn't allowed to create "
                    f"webhooks on '{resource}' — admin access to the repository "
                    f"is required: {error_msg}"
                )
            raise ValueError(f"GitHub returned error: {error_msg}")

        resp = response.json()
        webhook_id = resp["id"]
        config = resp["config"]

        return str(webhook_id), config

    async def _deregister_webhook(
        self, webhook: integrations.Webhook, credentials: Credentials
    ) -> WebhookCleanup | None:
        webhook_type = self.WebhookType(webhook.webhook_type)
        if webhook.credentials_id != credentials.id:
            raise ValueError(
                f"Webhook #{mask_credential(webhook.id)} does not belong to credentials {credentials.id}"
            )

        headers = {
            **self.GITHUB_API_DEFAULT_HEADERS,
            "Authorization": credentials.auth_header(),
        }

        if webhook_type == self.WebhookType.REPO:
            repo = webhook.resource
            delete_url = f"{self.GITHUB_API_URL}/repos/{repo}/hooks/{webhook.provider_webhook_id}"  # noqa
        else:
            raise NotImplementedError(
                f"Unsupported webhook type '{webhook.webhook_type}'"
            )

        # Read the status ourselves: with `raise_for_status` a 404 raises before
        # it can be told apart from a real failure, and the caller then keeps
        # the webhook's record. One attempt, as before.
        response = await Requests(raise_for_status=False, retry_max_attempts=1).delete(
            delete_url, headers=headers
        )

        if response.status == 204:
            return
        if response.status == 404:
            # GitHub has no such hook for these credentials: it was deleted
            # already (by hand, or with its repo), or the credentials can no
            # longer see the repo, which GitHub also answers with 404. Either
            # way these credentials can't remove anything, so let the caller
            # drop the record instead of reusing it for a hook that won't fire.
            # Warn, since in the second case the hook may still exist on
            # GitHub; its deliveries are refused once the record is gone.
            logger.warning(
                f"GitHub hook {webhook.provider_webhook_id} for webhook "
                f"#{mask_credential(webhook.id)} on '{webhook.resource}' was not "
                "found with the given credentials (404). "
                "If the credentials lost access to the repo, the hook may still "
                "exist there and need removing in the repo's webhook settings"
            )
            return WebhookCleanup.UNCONFIRMED

        error_msg = extract_github_error_msg(response)
        raise ValueError(
            f"Failed to delete GitHub webhook (HTTP {response.status}): {error_msg}"
        )


def extract_github_error_msg(response: Response) -> str:
    # A proxy in front of GitHub, or a 5xx page, may not answer with a JSON
    # object; fall back to the status rather than masking the real failure.
    try:
        resp = response.json()
    except ValueError:
        resp = None
    if not isinstance(resp, dict):
        return f"HTTP {response.status}"

    error_msgs = []
    if resp.get("message"):
        error_msgs.append(resp["message"])
    if resp.get("errors"):
        error_msgs.extend(f"* {err.get('message', err)}" for err in resp["errors"])
    if resp.get("error"):
        if isinstance(resp["error"], dict):
            error_msgs.append(resp["error"].get("message", resp["error"]))
        else:
            error_msgs.append(resp["error"])
    return "\n".join(str(msg) for msg in error_msgs) or f"HTTP {response.status}"
