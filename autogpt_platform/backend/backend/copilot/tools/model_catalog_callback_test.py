"""Recover a paid chat run from the provider's signed completion callback."""

import base64
import hashlib
import hmac
import json
import time
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from fastapi import FastAPI
from redis.exceptions import TimeoutError as RedisTimeoutError

from backend.api.features.integrations import model_callbacks
from backend.api.features.integrations.router import router
from backend.blocks.fal._auth import TEST_CREDENTIALS
from backend.copilot.model_catalog import handoff, jobs
from backend.integrations.credentials_store import replicate_credentials
from backend.util.request import HTTPServerError

from ._model_catalog_fixtures import MODEL, PREPARE
from ._model_catalog_fixtures import catalog_service as catalog_service

pytestmark = pytest.mark.asyncio(loop_scope="session")


@pytest.fixture(autouse=True)
def clear_callback_keys():
    def clear():
        model_callbacks._fal_public_keys.cache_clear()
        model_callbacks._replicate_secret.cache_clear()

    clear()
    yield
    clear()


@pytest.mark.parametrize("provider", ["fal", "replicate"])
@pytest.mark.parametrize("failure", ["lost_response", "failed_acceptance"])
async def test_callback_recovers_without_repeating_a_paid_submission(
    service, monkeypatch, provider, failure
):
    app = FastAPI()
    app.include_router(router, prefix="/api/integrations")
    replicate = provider == "replicate"
    if replicate:
        service.provider = "replicate"
        service.credential = replicate_credentials
        quote = await service.run(
            action="prepare", model_id="test/images", inputs={"num_outputs": 3}
        )
    else:
        quote = await service.run(**PREPARE)
    token = quote["request_id"]
    callbacks = []
    respond = service.respond
    secret = b"test-replicate-signing-key"
    private = Ed25519PrivateKey.generate()
    public = base64.urlsafe_b64encode(private.public_key().public_bytes_raw()).decode()
    jwks = MagicMock(ok=True)
    jwks.json.return_value = {
        "keys": [{"kty": "OKP", "crv": "Ed25519", "x": public.rstrip("=")}]
    }
    account = MagicMock(fal_webhook_user_id="account")
    monkeypatch.setattr(model_callbacks, "Settings", lambda: MagicMock(secrets=account))
    fetch = AsyncMock(side_effect=[HTTPServerError("outage", 502), jwks])
    monkeypatch.setattr(model_callbacks, "Requests", lambda: MagicMock(get=fetch))
    secret_requests = []

    def provider_response(request):
        if request.url.path == "/v1/webhooks/default/secret":
            secret_requests.append(request)
            if len(secret_requests) == 1:
                return httpx.Response(502)
            return {"key": "whsec_" + base64.b64encode(secret).decode()}
        result = respond(request)
        if request.url.path in {"/" + MODEL, "/v1/predictions"}:
            callbacks.append(
                json.loads(request.content)["webhook"]
                if replicate
                else request.url.params["fal_webhook"]
            )
            if failure == "lost_response":
                raise TimeoutError(
                    "provider accepted the job before the worker stopped"
                )
        return result

    monkeypatch.setattr(service, "respond", provider_response)
    with monkeypatch.context() as outage:
        if failure == "failed_acceptance":
            outage.setattr(
                handoff,
                "hash_compare_and_set",
                AsyncMock(side_effect=RedisTimeoutError),
            )
        assert "error" in await service.run(action="run", request_id=token)
    (url,) = callbacks
    assert url.startswith(
        service.callback_base + "/api/integrations/model-catalog/webhooks/"
    )
    assert token not in url
    assert "error" in await service.run(action="run", request_id=token)
    await service.reconcile()
    status = await service.run(action="status", request_id=token)
    assert (
        status["status"] == "unconfirmed"
        and status["credits_reserved"] == quote["credits"]
    )
    assert not await service.store.zcard(jobs.PENDING)

    body = b'{"id":"xyz","request_id":"abc","status":"failed","output":"untrusted"}'

    def headers(timestamp):
        if replicate:
            message = f"event.{timestamp}.".encode() + body
            signature = base64.b64encode(
                hmac.digest(secret, message, "sha256")
            ).decode()
            return {
                "webhook-id": "event",
                "webhook-timestamp": timestamp,
                "webhook-signature": "v1," + signature,
            }
        message = (
            f"abc\naccount\n{timestamp}\n{hashlib.sha256(body).hexdigest()}".encode()
        )
        return {
            "x-fal-webhook-request-id": "abc",
            "x-fal-webhook-user-id": "account",
            "x-fal-webhook-timestamp": timestamp,
            "x-fal-webhook-signature": private.sign(message).hex(),
        }

    signed = headers(str(int(time.time())))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app)) as client:
        if not replicate:
            account.fal_webhook_user_id = ""
            assert (
                await client.post(url, content=body, headers=signed)
            ).status_code == 503
            account.fal_webhook_user_id = "other"
            assert (
                await client.post(url, content=body, headers=signed)
            ).status_code == 400
            fetch.assert_not_awaited()
            account.fal_webhook_user_id = "account"
        assert (await client.post(url, content=body, headers=signed)).status_code == 503
        assert (
            await client.post(url, content=body + b" ", headers=signed)
        ).status_code == 400
        assert (
            await client.post(url, content=body, headers=headers("1"))
        ).status_code == 400
        prefix, credential, suffix = url.rsplit("/", 2)
        altered = credential[:-1] + ("a" if credential[-1] != "a" else "b")
        wrong = f"{prefix}/{altered}/{suffix}"
        assert (
            await client.post(wrong, content=body, headers=signed)
        ).status_code == 204
        assert not await service.store.zcard(jobs.PENDING)
        assert (await client.post(url, content=body, headers=signed)).status_code == 204
        assert await service.store.zcard(jobs.PENDING) == 1
        service.state = "COMPLETED"
        await service.reconcile()
        assert (await client.post(url, content=body, headers=signed)).status_code == 204
    result = await service.run(action="status", request_id=token)
    assert (len(secret_requests) if replicate else fetch.await_count) == 2
    assert result["status"] == "succeeded"
    assert len(result["files"]) == (3 if replicate else 1)
    assert service.wallet.debits == ([2] if replicate else [21, -6])
    assert len(service.submissions) == 1
    assert not await service.store.hlen(jobs.ACCEPTED)
    assert not await service.store.zcard(jobs.PENDING)


@pytest.mark.parametrize("personal", [True, False])
async def test_no_callback_to_non_https_or_for_personal_keys(
    service, monkeypatch, personal
):
    if personal:
        service.credential = TEST_CREDENTIALS
    else:
        service.callback_base = "http://localhost:8000"
    respond = service.respond

    def inspect(request):
        if request.url.path == "/" + MODEL:
            assert "fal_webhook" not in request.url.params
        return respond(request)

    monkeypatch.setattr(service, "respond", inspect)
    token = (await service.run(**PREPARE))["request_id"]
    assert (await service.run(action="run", request_id=token))["status"] == "pending"
    service.state = "COMPLETED"
    assert (await service.run(action="status", request_id=token))[
        "status"
    ] == "succeeded"
    assert not await service.store.hlen(jobs.ACCEPTED)
