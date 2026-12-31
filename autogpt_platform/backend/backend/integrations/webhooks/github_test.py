from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pydantic import SecretStr

from backend.data import integrations
from backend.data.model import APIKeyCredentials
from backend.integrations.providers import ProviderName
from backend.integrations.webhooks.cleanup import WebhookCleanup, local_record_removed
from backend.integrations.webhooks.github import (
    GithubWebhooksManager,
    GithubWebhookType,
)


def make_webhook() -> integrations.Webhook:
    return integrations.Webhook(
        id="webhook_123",
        user_id="user_123",
        provider=ProviderName.GITHUB,
        credentials_id="creds_123",
        webhook_type=GithubWebhookType.REPO,
        resource="octo-org/octo-repo",
        events=["pull_request.opened"],
        config={},
        secret="webhook-secret",
        provider_webhook_id="4242",
    )


def github_credentials(credentials_id: str = "creds_123") -> APIKeyCredentials:
    return APIKeyCredentials(
        id=credentials_id,
        provider="github",
        api_key=SecretStr("ghp_test"),
        title="GitHub token",
        expires_at=None,
    )


def make_response(status: int, body: object = None) -> MagicMock:
    response = MagicMock()
    response.status = status
    if isinstance(body, Exception):
        response.json = MagicMock(side_effect=body)
    else:
        response.json = MagicMock(return_value={} if body is None else body)
    return response


def patch_requests(response: MagicMock):
    """Patch the `Requests` class the GitHub manager builds its client from,
    so a test sees how the client was configured as well as what it sent."""
    requests_cls = MagicMock()
    requests_cls.return_value.delete = AsyncMock(return_value=response)
    return patch("backend.integrations.webhooks.github.Requests", requests_cls)


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [204, 404])
async def test_deregister_webhook_accepts_deleted_or_missing_hook(
    status: int, caplog: pytest.LogCaptureFixture
) -> None:
    with patch_requests(make_response(status)) as requests_cls:
        await GithubWebhooksManager()._deregister_webhook(
            make_webhook(), github_credentials()
        )

    # A 404 may only mean the credentials lost access, so the hook may still
    # be on GitHub: that must be visible rather than reported as clean.
    assert ("may still exist" in caplog.text) == (status == 404)

    # The status must reach this code: a client that raises on 4xx turns a
    # 404 into an exception, and the caller then keeps the stale record.
    requests_cls.assert_called_once_with(raise_for_status=False, retry_max_attempts=1)
    delete = requests_cls.return_value.delete
    delete.assert_awaited_once()
    assert (
        delete.call_args.args[0]
        == "https://api.github.com/repos/octo-org/octo-repo/hooks/4242"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status, body, expected",
    [
        (403, {"message": "Must have admin rights to Repository."}, "admin rights"),
        (500, {"message": "Server Error"}, "Server Error"),
        (502, ValueError("not JSON"), "HTTP 502"),
        (422, {}, "HTTP 422"),
    ],
)
async def test_deregister_webhook_raises_github_error(
    status: int, body: object, expected: str
) -> None:
    with patch_requests(make_response(status, body)):
        with pytest.raises(ValueError) as exc_info:
            await GithubWebhooksManager()._deregister_webhook(
                make_webhook(), github_credentials()
            )

    assert expected in str(exc_info.value)
    assert f"HTTP {status}" in str(exc_info.value)


@pytest.mark.asyncio
async def test_deregister_webhook_rejects_other_credentials() -> None:
    with patch_requests(make_response(204)) as requests_cls:
        with pytest.raises(ValueError, match="does not belong"):
            await GithubWebhooksManager()._deregister_webhook(
                make_webhook(), github_credentials("creds_other")
            )

    requests_cls.return_value.delete.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("status, row_deleted", [(404, True), (403, False)])
async def test_prune_webhook_if_dangling_drops_record_only_when_hook_is_gone(
    status: int, row_deleted: bool
) -> None:
    """A hook GitHub no longer has must not leave its record behind: an
    auto-setup trigger on the same repo would reuse it and never fire."""
    webhook = make_webhook()
    with (
        patch_requests(make_response(status, {"message": "Forbidden"})),
        patch(
            "backend.integrations.webhooks._base.integrations.get_webhook",
            new=AsyncMock(return_value=webhook),
        ),
        patch(
            "backend.integrations.webhooks._base.integrations.webhooks_have_triggers",
            new=AsyncMock(return_value=False),
        ),
        patch(
            "backend.integrations.webhooks._base.integrations.delete_unused_webhook",
            new=AsyncMock(return_value=True),
        ) as delete_webhook,
    ):
        manager = GithubWebhooksManager()
        if row_deleted:
            assert await manager.prune_webhook_if_dangling(
                "user_123", webhook.id, github_credentials()
            )
        else:
            with pytest.raises(ValueError):
                await manager.prune_webhook_if_dangling(
                    "user_123", webhook.id, github_credentials()
                )

    if row_deleted:
        delete_webhook.assert_awaited_once_with("user_123", webhook.id)
    else:
        delete_webhook.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status, guarded, row_removed, uncertain",
    [
        (204, False, True, False),
        (404, True, True, True),
        # A preset attached during the request: the row stays, the warning too.
        (404, True, False, True),
    ],
)
async def test_disconnect_reports_unconfirmed_provider_cleanup(
    status, guarded, row_removed, uncertain, mocker
):
    from backend.api.features.integrations import router

    webhook = make_webhook()
    mocker.patch.object(
        router, "get_all_webhooks_by_creds", AsyncMock(return_value=[webhook])
    )
    mocker.patch.object(router, "unlink_webhook_triggers", AsyncMock())
    mocker.patch.object(
        router, "get_webhook_manager", return_value=GithubWebhooksManager()
    )
    mocker.patch.object(integrations, "get_webhook", AsyncMock(return_value=webhook))
    mocker.patch.object(
        integrations, "webhooks_have_triggers", AsyncMock(return_value=False)
    )
    method = "delete_unused_webhook" if guarded else "delete_webhook"
    delete = mocker.patch.object(
        integrations, method, AsyncMock(return_value=row_removed)
    )
    with patch_requests(make_response(status)):
        left = await router.remove_all_webhooks_for_credentials(
            "user_123", github_credentials(), force=True
        )

    assert left is uncertain
    delete.assert_awaited_once_with("user_123", webhook.id)


@pytest.mark.asyncio
async def test_hidden_hook_is_kept_if_a_preset_attached_during_delete(mocker):
    webhook = make_webhook()
    mocker.patch.object(integrations, "get_webhook", AsyncMock(return_value=webhook))
    mocker.patch.object(
        integrations, "webhooks_have_triggers", AsyncMock(return_value=False)
    )
    delete = mocker.patch.object(integrations, "delete_webhook", AsyncMock())
    tx = mocker.patch.object(
        integrations, "transaction"
    ).return_value.__aenter__.return_value
    lock = mocker.patch.object(
        integrations,
        "query_raw_with_schema",
        AsyncMock(return_value=[{"id": webhook.id}]),
    )
    guarded_delete = tx.integrationwebhook.delete_many = AsyncMock(return_value=0)

    with patch_requests(make_response(404)):
        removed = await GithubWebhooksManager().prune_webhook_if_dangling(
            "user_123", webhook.id, github_credentials()
        )

    assert removed is WebhookCleanup.KEPT_UNCONFIRMED
    assert not local_record_removed(removed)
    sql, *params = lock.await_args.args
    assert "FOR UPDATE" in sql
    assert 'WHERE id = $1 AND "userId" = $2' in sql
    assert params == [webhook.id, "user_123"]
    assert lock.await_args.kwargs["client"] is tx
    guarded_delete.assert_awaited_once_with(
        where={
            "id": webhook.id,
            "userId": "user_123",
            "AgentPresets": {"none": {}},
            "AgentNodes": {"none": {}},
        }
    )
    delete.assert_not_awaited()
