"""
Tests for the webhook ingress endpoint's signature verification path.

The endpoint is intentionally unauthenticated and delegates per-provider
signature checks to each manager's `verify_signature`. This file pins:

* Providers that DO sign (GitHub, Telegram, Exa, Airtable) reject
  missing/invalid sigs and accept valid ones, including correct use of the
  platform-issued signing secret (Exa's `config["exa_secret"]`, Airtable's
  base64-decoded `config["mac_secret"]`).
* Exa refuses a correctly signed delivery whose timestamp is far from now, and
  a Search Monitor trigger set up as a preset enforces the monitor secret kept
  in the preset's trigger config.
* Generic webhook honors an optional `secret_token` on the triggered block:
  passes through when unset, enforces when set.
* Unsigned Compass and legacy Slant3D subscriptions pass through; Slant3D v2 verifies signatures.
* A webhook registered under one provider can't be processed via a different
  provider's ingress path (the manager is selected from the URL provider).
* `verify_signature` runs before `validate_payload` and before the owner's
  credentials are loaded (call ordering).
"""

import base64
import hashlib
import hmac
import json
import time
from contextlib import ExitStack, asynccontextmanager
from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock, patch

import fastapi
import fastapi.testclient
import pytest
from prisma.models import IntegrationWebhook

from backend.api.features.integrations import router as ingress_router
from backend.api.features.integrations.router import router
from backend.api.features.library.model import node_input_mask_key
from backend.api.middleware.body_limit import RequestBodyTooLarge
from backend.blocks import load_all_blocks
from backend.blocks._base import BlockWebhookConfig
from backend.data.integrations import Webhook, WebhookWithRelations
from backend.data.onboarding import complete_onboarding_step
from backend.data.onboarding_test_helpers import FAILING_REWARDS, fail_onboarding_reward
from backend.integrations.providers import ProviderName
from backend.integrations.webhooks import load_webhook_managers
from backend.sdk.registry import AutoRegistry
from backend.util.exceptions import NotFoundError
from backend.util.url_redaction import mask_credential

app = fastapi.FastAPI()
app.include_router(router)
# Surface downstream provider errors (e.g. ValueError from a payload-schema
# check) as 500 responses rather than propagating, so we can assert on
# response codes here. The contract under test is signature verification.
client = fastapi.testclient.TestClient(app, raise_server_exceptions=False)


WEBHOOK_ID = "wh-12345"
WEBHOOK_SECRET = "s" * 64
USER_ID = "user-1"


def _make_webhook(
    provider: ProviderName,
    *,
    secret: str = WEBHOOK_SECRET,
    config: dict | None = None,
    triggered_nodes=None,
    triggered_presets=None,
    organization_id: str | None = None,
    team_id: str | None = None,
) -> WebhookWithRelations:
    # `model_construct` skips field validation so we can pass duck-typed
    # stubs for `triggered_nodes`/`triggered_presets` instead of full
    # NodeModel / LibraryAgentPreset instances. The generic webhook manager
    # only reads `.input_default` / `.inputs` from those, so simple
    # MagicMocks suffice.
    return WebhookWithRelations.model_construct(
        id=WEBHOOK_ID,
        user_id=USER_ID,
        provider=provider,
        credentials_id="",
        webhook_type="test",
        resource="",
        events=[],
        config=config or {},
        secret=secret,
        provider_webhook_id="",
        organization_id=organization_id,
        team_id=team_id,
        triggered_nodes=triggered_nodes or [],
        triggered_presets=triggered_presets or [],
    )


def _patch_ingress(webhook):
    # Important: every downstream DB-touching call on the success path must be
    # mocked. Real Prisma calls inside FastAPI TestClient's blocking portal
    # would open connections on the portal's event loop, corrupting Prisma's
    # global client state for any session-scoped async fixture that runs
    # later in the suite (e.g. `oauth_test.py::test_user`).
    async def get_webhook(webhook_id: str, *, include_relations: bool = False):
        # Built per call: tests edit the webhook after `_make_webhook`.
        if include_relations:
            return webhook
        return Webhook.model_construct(
            **{name: getattr(webhook, name) for name in Webhook.model_fields}
        )

    async def preset_pages(webhook_id: str, page_size: int):
        presets = webhook.triggered_presets
        for start in range(0, len(presets), page_size):
            yield presets[start : start + page_size]

    return [
        patch(
            "backend.api.features.integrations.router.get_webhook",
            AsyncMock(side_effect=get_webhook),
        ),
        patch("backend.api.features.integrations.router.creds_manager"),
        patch(
            "backend.api.features.integrations.router.publish_webhook_event",
            AsyncMock(),
        ),
        patch(
            "backend.api.features.integrations.router.complete_onboarding_step",
            AsyncMock(),
        ),
        patch(
            "backend.api.features.integrations.router._execute_webhook_node_trigger",
            AsyncMock(),
        ),
        patch(
            "backend.api.features.integrations.router._execute_webhook_preset_trigger",
            AsyncMock(),
        ),
        patch(
            "backend.api.features.integrations.router.webhooks_have_triggers",
            AsyncMock(
                side_effect=lambda _ids: bool(
                    webhook.triggered_nodes or webhook.triggered_presets
                )
            ),
        ),
        patch(
            "backend.api.features.integrations.router.get_webhook_triggered_nodes",
            AsyncMock(side_effect=lambda _id: list(webhook.triggered_nodes)),
        ),
        patch(
            "backend.api.features.integrations.router.iter_webhook_triggered_presets",
            preset_pages,
        ),
    ]


def _post(provider: str, headers: dict | None = None, body: bytes = b"{}"):
    return client.post(
        f"/{provider}/webhooks/{WEBHOOK_ID}/ingress",
        content=body,
        headers={"Content-Type": "application/json", **(headers or {})},
    )


def _manager(provider: ProviderName):
    if provider == ProviderName.COMPASS:
        from backend.integrations.webhooks.compass import CompassWebhookManager

        return CompassWebhookManager()
    if provider == ProviderName.SLANT3D:
        from backend.integrations.webhooks.slant3d import Slant3DWebhooksManager

        return Slant3DWebhooksManager()
    if provider == ProviderName.GITHUB:
        from backend.integrations.webhooks.github import GithubWebhooksManager

        return GithubWebhooksManager()
    if provider == ProviderName.TELEGRAM:
        from backend.integrations.webhooks.telegram import TelegramWebhooksManager

        return TelegramWebhooksManager()
    if provider == ProviderName("exa"):
        from backend.blocks.exa._webhook import ExaWebhookManager

        return ExaWebhookManager()
    if provider == ProviderName("airtable"):
        from backend.blocks.airtable._webhook import AirtableWebhookManager

        return AirtableWebhookManager()
    if provider == ProviderName("generic_webhook"):
        from backend.blocks.generic_webhook._webhook import GenericWebhooksManager

        return GenericWebhooksManager()
    raise ValueError(f"No manager mapping for {provider}")


def _run(webhook, provider_path: str, **kwargs):
    """Boilerplate: patch the router's deps, set the right manager, fire request."""
    patches = _patch_ingress(webhook) + _stub_registry(_manager(webhook.provider))
    # ExitStack guarantees previously started patchers are stopped even if
    # a later one's __enter__ raises.
    with ExitStack() as stack:
        for p in patches:
            stack.enter_context(p)
        return _post(provider_path, **kwargs)


def _stub_registry(manager):
    # SDK providers register their managers only at app startup, which these
    # tests skip; the real registry is also case-sensitive.
    return [
        patch(
            "backend.api.features.integrations.router.supports_webhooks",
            return_value=True,
        ),
        patch(
            "backend.api.features.integrations.router.get_webhook_manager",
            return_value=manager,
        ),
    ]


def _run_counting_preset_runs(webhook, provider_path: str, **kwargs):
    """`_run`, also returning the stand-in that starts each attached preset's run."""
    preset_runs = AsyncMock()
    patches = (
        _patch_ingress(webhook)
        + _stub_registry(_manager(webhook.provider))
        + [
            patch(
                "backend.api.features.integrations.router."
                "_execute_webhook_preset_trigger",
                preset_runs,
            )
        ]
    )
    with ExitStack() as stack:
        for p in patches:
            stack.enter_context(p)
        return _post(provider_path, **kwargs), preset_runs


def _fresh_timestamp() -> str:
    return str(int(time.time()))


# ---------------------------------------------------------------------------
# Unsigned providers: default no-op verify, ingress passes through.
# ---------------------------------------------------------------------------


class TestUnsignedProvidersPassThrough:
    """Compass and legacy Slant3D subscriptions accept unsigned deliveries."""

    def test_compass_accepts_unsigned_request(self):
        webhook = _make_webhook(ProviderName.COMPASS)
        resp = _run(webhook, "compass")
        assert resp.status_code != 403, resp.text

    def test_legacy_slant3d_accepts_unsigned_request(self):
        webhook = _make_webhook(ProviderName.SLANT3D)
        # Use a Slant3D-shaped payload so the provider's own payload check
        # doesn't 500; the assertion is about signature, not schema.
        body = (
            b'{"orderId":"o","status":"shipped","trackingNumber":"t","carrierCode":"c"}'
        )
        resp = _run(webhook, "slant3d", body=body)
        assert resp.status_code != 403, resp.text


class TestSlant3DV2Signatures:
    def test_missing_signature_is_rejected(self):
        webhook = _make_webhook(ProviderName.SLANT3D, config={"api_version": 2})
        response = _run(webhook, "slant3d")
        assert response.status_code == 403

    def test_signed_delivery_passes_ingress(self):
        webhook = _make_webhook(ProviderName.SLANT3D, config={"api_version": 2})
        webhook.resource = "platform-1"
        body = b'{"platform_id":"platform-1","event_type":"order.shipped","data":{"order":{"public_id":"SLANT_123","status":"SHIPPED","tracking_number":"track-1"}}}'
        timestamp = str(int(time.time() * 1000))
        digest = hmac.new(
            WEBHOOK_SECRET.encode(), timestamp.encode() + b"." + body, hashlib.sha256
        ).hexdigest()
        response = _run(
            webhook,
            "slant3d",
            body=body,
            headers={
                "X-Webhook-Timestamp": timestamp,
                "X-Webhook-Signature-256": f"sha256={digest}",
            },
        )
        assert response.status_code == 200, response.text


# ---------------------------------------------------------------------------
# Always-signed providers (GitHub, Telegram): existing contract is intact.
# ---------------------------------------------------------------------------


class TestAlwaysSignedProviders:
    def test_github_missing_signature_403(self):
        webhook = _make_webhook(ProviderName.GITHUB)
        resp = _run(webhook, "github", headers={"X-GitHub-Event": "push"})
        assert resp.status_code == 403, resp.text

    def test_github_wrong_signature_403(self):
        webhook = _make_webhook(ProviderName.GITHUB)
        body = b'{"x":1}'
        # HMAC over the same body but using a different secret — well-formed
        # `sha256=...` header, wrong digest.
        wrong_sig = (
            "sha256=" + hmac.new(b"other-secret", body, hashlib.sha256).hexdigest()
        )
        resp = _run(
            webhook,
            "github",
            body=body,
            headers={"X-Hub-Signature-256": wrong_sig, "X-GitHub-Event": "push"},
        )
        assert resp.status_code == 403, resp.text

    def test_github_correct_signature_accepted(self):
        webhook = _make_webhook(ProviderName.GITHUB)
        body = b'{"x":1}'
        sig = (
            "sha256="
            + hmac.new(WEBHOOK_SECRET.encode(), body, hashlib.sha256).hexdigest()
        )
        resp = _run(
            webhook,
            "github",
            body=body,
            headers={"X-Hub-Signature-256": sig, "X-GitHub-Event": "push"},
        )
        assert resp.status_code != 403, resp.text

    def test_telegram_missing_signature_403(self):
        webhook = _make_webhook(ProviderName.TELEGRAM)
        resp = _run(webhook, "telegram")
        assert resp.status_code == 403, resp.text

    def test_telegram_wrong_token_403(self):
        webhook = _make_webhook(ProviderName.TELEGRAM)
        resp = _run(
            webhook,
            "telegram",
            headers={"X-Telegram-Bot-Api-Secret-Token": "wrong-token"},
        )
        assert resp.status_code == 403, resp.text

    def test_telegram_correct_signature_accepted(self):
        webhook = _make_webhook(ProviderName.TELEGRAM)
        resp = _run(
            webhook,
            "telegram",
            headers={"X-Telegram-Bot-Api-Secret-Token": WEBHOOK_SECRET},
        )
        assert resp.status_code != 403, resp.text


# ---------------------------------------------------------------------------
# Exa signature verification.
# ---------------------------------------------------------------------------


class TestExaSignature:
    """Exa enforces a correct `Exa-Signature` header of the form
    `t=<ts>,v1=<hex>`, where the signed payload is `<ts>.<raw body>` and the
    HMAC key is `config["exa_secret"]`.
    See https://docs.exa.ai/websets/api/webhooks/verifying-signatures"""

    EXA_SECRET = "exa-signing-secret-deadbeef"

    def _webhook(self):
        return _make_webhook(
            ProviderName("exa"), config={"exa_secret": self.EXA_SECRET}
        )

    def _header(self, body: bytes, ts: str | None = None) -> str:
        ts = ts or _fresh_timestamp()
        sig = hmac.new(
            self.EXA_SECRET.encode(), f"{ts}.".encode() + body, hashlib.sha256
        ).hexdigest()
        return f"t={ts},v1={sig}"

    def test_missing_signature_403(self):
        resp = _run(self._webhook(), "exa")
        assert resp.status_code == 403, resp.text

    def test_malformed_signature_403(self):
        resp = _run(self._webhook(), "exa", headers={"Exa-Signature": "nope"})
        assert resp.status_code == 403, resp.text

    def test_wrong_signature_403(self):
        resp = _run(
            self._webhook(),
            "exa",
            headers={"Exa-Signature": f"t={_fresh_timestamp()},v1=deadbeef"},
        )
        assert resp.status_code == 403, resp.text
        assert resp.json()["detail"] == "Invalid webhook signature"

    def test_signature_over_body_only_rejected(self):
        """A signature computed over the raw body WITHOUT the `<ts>.` prefix
        (the previous broken implementation) must NOT verify."""
        body = b'{"eventType":"webset.created"}'
        body_only_sig = hmac.new(
            self.EXA_SECRET.encode(), body, hashlib.sha256
        ).hexdigest()
        resp = _run(
            self._webhook(),
            "exa",
            body=body,
            headers={"Exa-Signature": f"t={_fresh_timestamp()},v1={body_only_sig}"},
        )
        assert resp.status_code == 403, resp.text
        assert resp.json()["detail"] == "Invalid webhook signature"

    @pytest.mark.parametrize("offset", [-3600, 3600])
    def test_correctly_signed_delivery_an_hour_off_403(self, offset: int):
        """A delivery signed with the right secret is refused when its timestamp
        is far from now, so an old delivery can't be sent again."""
        body = b'{"eventType":"webset.created"}'
        ts = str(int(time.time()) + offset)
        resp = _run(
            self._webhook(),
            "exa",
            body=body,
            headers={"Exa-Signature": self._header(body, ts)},
        )
        assert resp.status_code == 403, resp.text

    def test_correct_signature_accepted(self):
        body = b'{"eventType":"webset.created"}'
        resp = _run(
            self._webhook(),
            "exa",
            body=body,
            headers={"Exa-Signature": self._header(body)},
        )
        assert resp.status_code != 403, resp.text

    def test_missing_config_secret_403(self):
        """If a stored Exa webhook somehow lacks `config["exa_secret"]`
        (e.g. legacy DB row), we must fail-closed rather than silently
        accept."""
        wh = _make_webhook(ProviderName("exa"), config={})
        resp = _run(
            wh, "exa", headers={"Exa-Signature": f"t={_fresh_timestamp()},v1=anything"}
        )
        assert resp.status_code == 403, resp.text


class TestExaSearchMonitorPresetTrigger:
    """A Search Monitor trigger set up as a preset keeps the monitor's secret in
    the trigger config the preset stores beside its graph inputs. Once the secret
    is pasted there, only a recent delivery signed with it starts the workflow."""

    MONITOR_SECRET = "whsec-monitor-secret"  # pragma: allowlist secret
    TRIGGER_NODE_ID = "5b0f3c1e-7d2a-4e8f-9a6b-2c4d6e8f0a1b"
    BODY = b'{"id":"evt_1","type":"monitor.run.completed","data":{}}'

    def _webhook(self) -> WebhookWithRelations:
        """The webhook as ``get_webhook(..., include_relations=True)`` loads it
        once trigger setup has stored the preset's rows."""
        now = datetime.now(UTC)
        webhook_row = {
            "id": WEBHOOK_ID,
            "createdAt": now,
            "userId": USER_ID,
            "organizationId": "org-1",
            "provider": "exa",
            "credentialsId": "",
            "webhookType": "search_monitor",
            "resource": "",
            "events": ["monitor_run_completed"],
            "config": "{}",
            "secret": WEBHOOK_SECRET,
            "providerWebhookId": "",
            "visibility": "PRIVATE",
        }
        trigger_config = {
            "webhook_secret": self.MONITOR_SECRET,
            "events": {"monitor_run_completed": True},
        }
        preset_row = {
            "id": "preset-1",
            "createdAt": now,
            "updatedAt": now,
            "name": "Monitor alerts",
            "description": "",
            "isActive": True,
            "userId": USER_ID,
            "organizationId": "org-1",
            "agentGraphId": "graph-1",
            "agentGraphVersion": 1,
            "webhookId": WEBHOOK_ID,
            "Webhook": webhook_row,
            "deactivatedByExpertArchive": False,
            "isDeleted": False,
            "visibility": "PRIVATE",
            "InputPresets": [
                {
                    "id": "in-1",
                    "time": now,
                    "name": "topic",
                    "data": json.dumps("news"),
                },
                {
                    "id": "in-2",
                    "time": now,
                    "name": node_input_mask_key(self.TRIGGER_NODE_ID),
                    "data": json.dumps(trigger_config),
                },
            ],
        }
        return WebhookWithRelations.from_db(
            IntegrationWebhook.model_validate(
                {**webhook_row, "AgentNodes": [], "AgentPresets": [preset_row]}
            )
        )

    def _signed(self, secret: str, ts: str) -> dict[str, str]:
        sig = hmac.new(
            secret.encode(), f"{ts}.".encode() + self.BODY, hashlib.sha256
        ).hexdigest()
        return {"Exa-Signature": f"t={ts},v1={sig}"}

    def test_a_recent_signed_delivery_runs_the_preset(self):
        resp, preset_runs = _run_counting_preset_runs(
            self._webhook(),
            "exa",
            body=self.BODY,
            headers=self._signed(self.MONITOR_SECRET, _fresh_timestamp()),
        )

        assert resp.status_code == 200, resp.text
        preset_runs.assert_awaited_once()
        preset, _, webhook_id, event_type, payload = preset_runs.await_args.args
        assert (preset.id, webhook_id) == ("preset-1", WEBHOOK_ID)
        assert event_type == "monitor_run_completed"
        assert payload == json.loads(self.BODY)

    @pytest.mark.parametrize(
        "signing_secret, age",
        [
            pytest.param(None, 0, id="unsigned"),
            pytest.param("some-other-secret", 0, id="other-secret"),
            pytest.param(MONITOR_SECRET, 3600, id="signed-an-hour-ago"),
        ],
    )
    def test_any_other_delivery_runs_nothing(self, signing_secret, age):
        headers = (
            self._signed(signing_secret, str(int(time.time()) - age))
            if signing_secret
            else {}
        )
        resp, preset_runs = _run_counting_preset_runs(
            self._webhook(), "exa", body=self.BODY, headers=headers
        )

        assert resp.status_code == 403, resp.text
        preset_runs.assert_not_awaited()


# ---------------------------------------------------------------------------
# Airtable signature verification.
# ---------------------------------------------------------------------------


class TestAirtableSignature:
    """Airtable's signing key is stored base64-encoded as Airtable returns it
    — must be decoded before use as the HMAC key. Header format is
    `hmac-sha256=<hex>`."""

    AIRTABLE_RAW_KEY = b"airtable-binary-signing-key-32-byte-x"
    AIRTABLE_B64_KEY = base64.b64encode(AIRTABLE_RAW_KEY).decode()

    def _webhook(self, config_override: dict | None = None):
        cfg = (
            {"mac_secret": self.AIRTABLE_B64_KEY}
            if config_override is None
            else config_override
        )
        return _make_webhook(ProviderName("airtable"), config=cfg)

    def _expected_header(self, body: bytes) -> str:
        return (
            "hmac-sha256="
            + hmac.new(self.AIRTABLE_RAW_KEY, body, hashlib.sha256).hexdigest()
        )

    def test_missing_signature_403(self):
        resp = _run(self._webhook(), "airtable")
        assert resp.status_code == 403, resp.text

    def test_correct_signature_accepted(self):
        body = b'{"base":{"id":"app"},"webhook":{"id":"w"},"timestamp":"t"}'
        resp = _run(
            self._webhook(),
            "airtable",
            body=body,
            headers={"X-Airtable-Content-MAC": self._expected_header(body)},
        )
        assert resp.status_code != 403, resp.text

    def test_missing_config_mac_secret_403(self):
        """Symmetric with the Exa case: a stored Airtable webhook lacking
        `config["mac_secret"]` (legacy/corrupted row) must fail-closed, not
        silently accept the request."""
        wh = self._webhook(config_override={})
        resp = _run(
            wh,
            "airtable",
            headers={"X-Airtable-Content-MAC": "hmac-sha256=anything"},
        )
        assert resp.status_code == 403, resp.text

    def test_base64_string_used_as_key_would_fail(self):
        """Regression: the previous implementation used the base64 STRING as
        the HMAC key. A signature built that way must NOT verify under the
        new (correct) implementation that base64-decodes first."""
        body = b'{"base":{"id":"app"},"webhook":{"id":"w"},"timestamp":"t"}'
        wrong_sig = (
            "hmac-sha256="
            + hmac.new(self.AIRTABLE_B64_KEY.encode(), body, hashlib.sha256).hexdigest()
        )
        resp = _run(
            self._webhook(),
            "airtable",
            body=body,
            headers={"X-Airtable-Content-MAC": wrong_sig},
        )
        assert resp.status_code == 403, resp.text


# ---------------------------------------------------------------------------
# Generic webhook: optional secret_token on the triggered block.
# ---------------------------------------------------------------------------


class TestGenericWebhookOptionalToken:
    """Generic webhook is unauthenticated by default. When the user sets a
    `secret_token` on the trigger block, the manager requires inbound
    requests to echo it in `X-Webhook-Secret`."""

    def _webhook(self, secret_token: object = None):
        nodes = []
        if secret_token is not None:
            n = MagicMock()
            n.input_default = {"secret_token": secret_token}
            nodes.append(n)
        return _make_webhook(ProviderName("generic_webhook"), triggered_nodes=nodes)

    def test_no_token_configured_accepts_unsigned(self):
        resp = _run(self._webhook(secret_token=None), "generic_webhook")
        assert resp.status_code != 403, resp.text

    def test_empty_token_configured_accepts_unsigned(self):
        """An empty string for `secret_token` is treated as 'not set' — back
        compat for users who left the field blank."""
        resp = _run(self._webhook(secret_token=""), "generic_webhook")
        assert resp.status_code != 403, resp.text

    def test_token_configured_missing_header_403(self):
        resp = _run(self._webhook(secret_token="t0ken"), "generic_webhook")
        assert resp.status_code == 403, resp.text

    def test_token_configured_wrong_header_403(self):
        resp = _run(
            self._webhook(secret_token="t0ken"),
            "generic_webhook",
            headers={"X-Webhook-Secret": "nope"},
        )
        assert resp.status_code == 403, resp.text

    def test_token_configured_correct_header_accepted(self):
        resp = _run(
            self._webhook(secret_token="t0ken"),
            "generic_webhook",
            headers={"X-Webhook-Secret": "t0ken"},
        )
        assert resp.status_code != 403, resp.text

    @pytest.mark.parametrize("secret_token", [1234, 0, ["t0ken"]])
    def test_token_configured_but_not_text_403(self, secret_token):
        """A stored token that is not text is refused, not read as 'not set'."""
        resp = _run(self._webhook(secret_token=secret_token), "generic_webhook")
        assert resp.status_code == 403, resp.text
        assert "could not be read" in resp.text


# ---------------------------------------------------------------------------
# Provider path confusion: URL provider must match the stored webhook.
# ---------------------------------------------------------------------------


class TestProviderPathConfusion:
    """The ingress manager is selected from the URL `{provider}`, so a webhook
    registered under one provider must not be processable via another
    provider's path. Otherwise a secret-protected generic webhook's UUID,
    routed through an unsigned provider path (Compass/Slant3D), would run that
    provider's no-op verifier and bypass the configured `secret_token`.

    A mismatch returns the same 404 as a nonexistent webhook: a distinct status
    (e.g. 403) would confirm the ID exists under a different provider."""

    def _run_cross_provider(
        self, webhook, path_provider: str, url_manager_provider: ProviderName, **kwargs
    ):
        # Unlike `_run`, the manager comes from the URL path provider (what the
        # real router does) rather than the stored webhook's provider — that
        # divergence is the whole point of the attack being reproduced.
        patches = _patch_ingress(webhook) + _stub_registry(
            _manager(url_manager_provider)
        )
        with ExitStack() as stack:
            for p in patches:
                stack.enter_context(p)
            return _post(path_provider, **kwargs)

    def _secret_protected_generic(self):
        node = MagicMock()
        node.input_default = {"secret_token": "t0ken"}
        return _make_webhook(ProviderName("generic_webhook"), triggered_nodes=[node])

    def test_generic_secret_not_bypassable_via_compass_path(self):
        resp = self._run_cross_provider(
            self._secret_protected_generic(), "compass", ProviderName.COMPASS
        )
        assert resp.status_code == 404, resp.text
        # Response is indistinguishable from a genuinely nonexistent webhook.
        assert (
            resp.json()["detail"] == f"Webhook #{mask_credential(WEBHOOK_ID)} not found"
        )

    def test_generic_secret_not_bypassable_via_slant3d_path(self):
        resp = self._run_cross_provider(
            self._secret_protected_generic(), "slant3d", ProviderName.SLANT3D
        )
        assert resp.status_code == 404, resp.text
        assert (
            resp.json()["detail"] == f"Webhook #{mask_credential(WEBHOOK_ID)} not found"
        )

    def test_matching_provider_path_still_processes(self):
        # Control: the same webhook on its own path with the correct secret is
        # accepted — the guard rejects only provider mismatches.
        resp = self._run_cross_provider(
            self._secret_protected_generic(),
            "generic_webhook",
            ProviderName("generic_webhook"),
            headers={"X-Webhook-Secret": "t0ken"},
        )
        assert resp.status_code == 200, resp.text

    def test_matching_provider_different_case_accepted(self):
        # The guard compares case-insensitively: a same-provider request whose
        # path casing differs from the stored (canonical) value isn't rejected.
        webhook = _make_webhook(ProviderName.COMPASS)
        resp = self._run_cross_provider(webhook, "Compass", ProviderName.COMPASS)
        assert resp.status_code == 200, resp.text


# ---------------------------------------------------------------------------
# Ordering: verify_signature runs BEFORE validate_payload.
# ---------------------------------------------------------------------------


class TestVerificationOrder:
    """A future refactor must not invert these two calls — otherwise a
    payload parser (e.g. Airtable's `list_webhook_payloads` API call) could
    fire before the request is authenticated."""

    def test_validate_payload_not_called_on_bad_signature(self):
        webhook = _make_webhook(ProviderName.GITHUB)

        mock_manager = MagicMock()
        mock_manager.verify_signature = AsyncMock(
            side_effect=fastapi.HTTPException(status_code=403, detail="nope")
        )
        mock_manager.validate_payload = AsyncMock(return_value=({}, "evt"))

        patches = _patch_ingress(webhook) + [
            patch(
                "backend.api.features.integrations.router.get_webhook_manager",
                return_value=mock_manager,
            )
        ]
        with ExitStack() as stack:
            for p in patches:
                stack.enter_context(p)
            resp = _post("github")

        assert resp.status_code == 403
        mock_manager.verify_signature.assert_awaited_once()
        mock_manager.validate_payload.assert_not_called()

    @pytest.mark.parametrize("signature_ok", [False, True])
    def test_credentials_load_only_after_the_signature_passes(self, signature_ok: bool):
        """Loading can refresh the owner's OAuth token, so an unsigned delivery
        must not get that far; a signed one still gets them for its payload."""
        webhook = _make_webhook(ProviderName.GITHUB)
        webhook.credentials_id = "creds-1"
        credentials = MagicMock()

        mock_manager = MagicMock()
        mock_manager.verify_signature = AsyncMock(
            side_effect=(
                None
                if signature_ok
                else fastapi.HTTPException(status_code=403, detail="nope")
            )
        )
        mock_manager.validate_payload = AsyncMock(return_value=({}, "evt"))

        with ExitStack() as stack:
            _, creds_manager, *_ = [
                stack.enter_context(p) for p in _patch_ingress(webhook)
            ]
            # Looked up in the organization the webhook belongs to.
            scoped = creds_manager.scoped.return_value
            scoped.get = AsyncMock(return_value=credentials)
            stack.enter_context(
                patch(
                    "backend.api.features.integrations.router.get_webhook_manager",
                    return_value=mock_manager,
                )
            )
            resp = _post("github")

        if not signature_ok:
            assert resp.status_code == 403
            scoped.get.assert_not_called()
            return
        assert resp.status_code == 200, resp.text
        creds_manager.scoped.assert_called_once_with(webhook.organization_id)
        scoped.get.assert_awaited_once_with(USER_ID, "creds-1", allow_sdk_default=True)
        assert mock_manager.validate_payload.await_args.args[2] is credentials

    @pytest.mark.parametrize("provider", [ProviderName.GITHUB, ProviderName.TELEGRAM])
    def test_a_refused_delivery_reads_no_trigger(self, provider: ProviderName):
        """A webhook whose secret is stored on it is checked against its own row;
        the triggers attached to it are read only for an authentic delivery."""
        webhook = _make_webhook(provider, triggered_presets=[MagicMock()])
        with ExitStack() as stack:
            get_webhook, *_, have_triggers, get_nodes, _ = [
                stack.enter_context(p) for p in _patch_ingress(webhook)
            ]
            for p in _stub_registry(_manager(provider)):
                stack.enter_context(p)
            resp = _post(provider.value, headers={"X-GitHub-Event": "push"})

        assert resp.status_code == 403, resp.text
        assert [call.kwargs for call in get_webhook.await_args_list] == [{}]
        have_triggers.assert_not_awaited()
        get_nodes.assert_not_awaited()

    def test_a_banned_owners_credentials_are_not_loaded(self):
        webhook = _make_webhook(ProviderName.COMPASS)
        webhook.credentials_id = "creds-1"
        with ExitStack() as stack:
            _, creds_manager, *_ = [
                stack.enter_context(p) for p in _patch_ingress(webhook)
            ]
            scoped = creds_manager.scoped.return_value
            scoped.get = AsyncMock(return_value=MagicMock())
            for p in _stub_registry(_manager(ProviderName.COMPASS)) + [
                patch(
                    "backend.api.features.integrations.router.is_user_refused",
                    AsyncMock(return_value=True),
                )
            ]:
                stack.enter_context(p)
            resp = _post("compass")

        assert resp.status_code == 200
        scoped.get.assert_not_called()


def test_only_a_webhook_made_for_one_trigger_reads_its_triggers_before_the_check():
    """A webhook registered with the provider is shared by every trigger on the
    same credentials and events, so it must be checked against its own row."""
    shared: dict[tuple[str, str], bool] = {}
    for block_cls in load_all_blocks().values():
        config = block_cls().webhook_config
        if config is not None:
            kind = (ProviderName(config.provider).value, config.webhook_type)
            shared[kind] = shared.get(kind, False) or isinstance(
                config, BlockWebhookConfig
            )
    managers = {
        ProviderName(name).value: manager
        for name, manager in {
            **load_webhook_managers(),
            **AutoRegistry.get_webhook_managers(),
        }.items()
    }

    def opts_in(provider: str, webhook_type: str) -> bool:
        webhook = Webhook.model_construct(
            provider=ProviderName(provider), webhook_type=webhook_type
        )
        return managers[provider].signature_needs_triggers(webhook)

    opted_in = sorted(kind for kind in shared if opts_in(*kind))

    assert [kind for kind in opted_in if shared[kind]] == []
    assert opted_in == [
        ("allquiet", "incident"),
        ("exa", "search_monitor"),
        ("generic_webhook", "plain"),
    ]


# ---------------------------------------------------------------------------
# A body over the platform's size limit, raised while a manager reads it
# inside verify_signature, must not be relabelled as a bad signature.
# ---------------------------------------------------------------------------


def test_oversized_body_during_verify_signature_is_not_logged_as_a_bad_signature(
    caplog,
):
    webhook = _make_webhook(ProviderName.GITHUB)
    mock_manager = MagicMock()
    mock_manager.verify_signature = AsyncMock(side_effect=RequestBodyTooLarge())

    patches = _patch_ingress(webhook) + [
        patch(
            "backend.api.features.integrations.router.get_webhook_manager",
            return_value=mock_manager,
        )
    ]
    with ExitStack() as stack:
        for p in patches:
            stack.enter_context(p)
        resp = _post("github")

    assert resp.status_code == 413, resp.text
    assert "Signature verification failed" not in caplog.text


async def test_preset_trigger_refuses_foreign_owner(mocker):
    """A webhook only runs triggers owned by its owner: a preset owned by a
    different user must not enqueue execution under the webhook owner's context
    (GHSA-4m2w-qfr5-9f3v). Guards against a foreign preset bound before the
    create/set-webhook ownership checks were in place."""
    from backend.api.features.integrations import router as ingress_router

    add_exec = mocker.patch.object(
        ingress_router, "add_graph_execution", new_callable=AsyncMock
    )
    get_graph = mocker.patch.object(ingress_router, "get_graph", new_callable=AsyncMock)

    webhook = _make_webhook(ProviderName.GITHUB)  # owned by USER_ID
    foreign_preset = MagicMock(id="preset-x", user_id="attacker", is_active=True)

    await ingress_router._execute_webhook_preset_trigger(
        foreign_preset, webhook, WEBHOOK_ID, "pull_request", {}
    )

    # Bailed out before touching the graph or enqueuing anything.
    get_graph.assert_not_awaited()
    add_exec.assert_not_awaited()


async def test_preset_trigger_deactivates_only_when_the_graph_version_is_gone(mocker):
    """The graph read here locates the webhook input node; authorization to run
    happens in add_graph_execution. Without `skip_access_check` a read denial
    also reads as `None` and permanently disables a live trigger, which is a
    one-way write the user has to undo by hand.
    """
    from backend.api.features.integrations import router as ingress_router

    mocker.patch.object(ingress_router, "add_graph_execution", new_callable=AsyncMock)
    update = mocker.patch.object(
        ingress_router, "update_preset", new_callable=AsyncMock
    )
    get_graph = mocker.patch.object(
        ingress_router,
        "get_graph",
        new_callable=AsyncMock,
        return_value=_make_trigger_graph(),
    )
    preset = _make_expert_preset()
    preset.expert_id = None
    webhook = _make_webhook(ProviderName.GITHUB)

    await ingress_router._execute_webhook_preset_trigger(
        preset, webhook, WEBHOOK_ID, "pull_request", {}
    )

    assert get_graph.await_args.kwargs["skip_access_check"] is True
    update.assert_not_awaited()

    # Only a genuinely missing graph version disables the preset.
    get_graph.return_value = None
    await ingress_router._execute_webhook_preset_trigger(
        preset, webhook, WEBHOOK_ID, "pull_request", {}
    )

    update.assert_awaited_once_with(preset.user_id, preset.id, is_active=False)


def _make_expert_preset(
    *,
    organization_id: str | None = "personal-org",
    team_id: str | None = "personal-team",
):
    return MagicMock(
        id="preset-expert",
        user_id=USER_ID,
        is_active=True,
        expert_id="expert-1",
        organization_id=organization_id,
        team_id=team_id,
        graph_id="graph-1",
        graph_version=1,
        # Trigger config nests under the per-node mask key (trigger node id
        # "trigger-node" -> "trigger"); without it the run is skipped.
        inputs={"_node_input_mask_trigger": {}},
        credentials={},
    )


def _make_trigger_graph():
    trigger = MagicMock(id="trigger-node")
    trigger.block.is_triggered_by_event_type.return_value = True
    graph = MagicMock(webhook_input_node=trigger)
    return graph


async def test_expert_preset_trigger_uses_matching_personal_tenancy(mocker):
    from backend.api.features.integrations import router as ingress_router

    expert_store = MagicMock()
    expert_store.resolve_private_expert_tenancy = AsyncMock(
        return_value=("personal-org", "personal-team")
    )
    mocker.patch.object(ingress_router, "experts_db", return_value=expert_store)
    mocker.patch.object(
        ingress_router,
        "get_graph",
        new_callable=AsyncMock,
        return_value=_make_trigger_graph(),
    )
    add_exec = mocker.patch.object(
        ingress_router, "add_graph_execution", new_callable=AsyncMock
    )
    webhook = _make_webhook(
        ProviderName.GITHUB,
        organization_id="personal-org",
        team_id="personal-team",
    )
    preset = _make_expert_preset()

    await ingress_router._execute_webhook_preset_trigger(
        preset, webhook, WEBHOOK_ID, "pull_request", {"safe": True}
    )

    expert_store.resolve_private_expert_tenancy.assert_awaited_once_with(
        USER_ID, "expert-1"
    )
    add_exec.assert_awaited_once()
    assert add_exec.await_args.kwargs["organization_id"] == "personal-org"
    assert add_exec.await_args.kwargs["team_id"] == "personal-team"
    assert add_exec.await_args.kwargs["expert_id"] == "expert-1"


@pytest.mark.parametrize(
    ("preset_tenancy", "webhook_tenancy"),
    [
        (("shared-org", "shared-team"), ("personal-org", "personal-team")),
        (("personal-org", "personal-team"), ("shared-org", "shared-team")),
        (("personal-org", "wrong-team"), ("personal-org", "personal-team")),
        (("personal-org", "personal-team"), ("personal-org", "wrong-team")),
        ((None, None), ("personal-org", "personal-team")),
        (("personal-org", "personal-team"), (None, None)),
    ],
)
async def test_expert_preset_trigger_uses_current_tenancy_after_conversion(
    mocker, preset_tenancy, webhook_tenancy
):
    from backend.api.features.integrations import router as ingress_router

    expert_store = MagicMock()
    expert_store.resolve_private_expert_tenancy = AsyncMock(
        return_value=("personal-org", "personal-team")
    )
    mocker.patch.object(ingress_router, "experts_db", return_value=expert_store)
    get_graph = mocker.patch.object(
        ingress_router,
        "get_graph",
        new_callable=AsyncMock,
        return_value=_make_trigger_graph(),
    )
    add_exec = mocker.patch.object(
        ingress_router, "add_graph_execution", new_callable=AsyncMock
    )
    preset = _make_expert_preset(
        organization_id=preset_tenancy[0], team_id=preset_tenancy[1]
    )
    webhook = _make_webhook(
        ProviderName.GITHUB,
        organization_id=webhook_tenancy[0],
        team_id=webhook_tenancy[1],
    )

    await ingress_router._execute_webhook_preset_trigger(
        preset, webhook, WEBHOOK_ID, "pull_request", {}
    )

    get_graph.assert_awaited_once()
    add_exec.assert_awaited_once()
    assert add_exec.await_args.kwargs["organization_id"] == "personal-org"
    assert get_graph.await_args.kwargs["skip_access_check"] is True
    assert add_exec.await_args.kwargs["team_id"] == "personal-team"
    assert add_exec.await_args.kwargs["expert_id"] == "expert-1"


async def test_expert_preset_trigger_fails_closed_when_tenancy_lookup_fails(mocker):
    from backend.api.features.integrations import router as ingress_router

    expert_store = MagicMock()
    expert_store.resolve_private_expert_tenancy = AsyncMock(
        side_effect=RuntimeError("private lookup detail")
    )
    mocker.patch.object(ingress_router, "experts_db", return_value=expert_store)
    get_graph = mocker.patch.object(ingress_router, "get_graph", new_callable=AsyncMock)
    add_exec = mocker.patch.object(
        ingress_router, "add_graph_execution", new_callable=AsyncMock
    )
    webhook = _make_webhook(
        ProviderName.GITHUB,
        organization_id="personal-org",
        team_id="personal-team",
    )

    await ingress_router._execute_webhook_preset_trigger(
        _make_expert_preset(), webhook, WEBHOOK_ID, "pull_request", {}
    )

    get_graph.assert_not_awaited()
    add_exec.assert_not_awaited()


@pytest.fixture(autouse=True)
def allow_live_resource_access(mocker):
    # The owner may start background work there too (`background_start_refusal`).
    mocker.patch.object(
        ingress_router,
        "background_start_refusal",
        new=AsyncMock(return_value=None),
    )
    return mocker.patch.object(
        ingress_router,
        "has_live_resource_access",
        new=AsyncMock(return_value=True),
    )


@pytest.fixture(autouse=True)
def allow_live_preset_trigger(mocker):
    @asynccontextmanager
    async def live_preset(preset, _webhook):
        yield preset

    return mocker.patch.object(
        ingress_router,
        "_live_preset_webhook_trigger",
        new=live_preset,
    )


@pytest.fixture(autouse=True)
def allow_live_node_trigger(mocker):
    @asynccontextmanager
    async def live_node(_node, _webhook):
        yield True

    return mocker.patch.object(
        ingress_router,
        "_live_node_webhook_trigger",
        new=live_node,
    )


async def test_node_trigger_stops_after_resource_role_downgrade(
    mocker,
    allow_live_resource_access,
):
    allow_live_resource_access.return_value = False
    add_exec = mocker.patch.object(
        ingress_router,
        "add_graph_execution",
        new_callable=AsyncMock,
    )
    node = MagicMock(
        id="node-1",
        graph_id="graph-1",
        graph_version=1,
    )
    node.is_triggered_by_event_type.return_value = True
    webhook = _make_webhook(
        ProviderName.GITHUB,
        organization_id="org-1",
        team_id="team-1",
    )
    mocker.patch.object(
        ingress_router.PrismaAgentGraph,
        "prisma",
        return_value=MagicMock(
            find_unique=AsyncMock(
                return_value=MagicMock(
                    userId=USER_ID,
                    organizationId="org-1",
                    teamId="team-1",
                )
            )
        ),
    )

    await ingress_router._execute_webhook_node_trigger(
        node,
        webhook,
        WEBHOOK_ID,
        "pull_request",
        {},
    )

    allow_live_resource_access.assert_awaited_once_with(
        USER_ID,
        "org-1",
        "team-1",
        "execute",
    )
    add_exec.assert_not_awaited()


async def test_legacy_node_webhook_uses_attached_graph_tenant(mocker):
    add_exec = mocker.patch.object(
        ingress_router,
        "add_graph_execution",
        new_callable=AsyncMock,
    )
    graph_lookup = AsyncMock(
        return_value=MagicMock(
            userId=USER_ID,
            organizationId="consumer-org",
            teamId="consumer-team",
        )
    )
    mocker.patch.object(
        ingress_router.PrismaAgentGraph,
        "prisma",
        return_value=MagicMock(find_unique=graph_lookup),
    )
    node = MagicMock(id="node-1", graph_id="graph-1", graph_version=1)
    node.is_triggered_by_event_type.return_value = True

    await ingress_router._execute_webhook_node_trigger(
        node,
        _make_webhook(ProviderName.GITHUB),
        WEBHOOK_ID,
        "pull_request",
        {},
    )

    add_exec.assert_awaited_once()
    assert add_exec.await_args.kwargs["organization_id"] == "consumer-org"
    assert add_exec.await_args.kwargs["team_id"] == "consumer-team"


async def test_preset_trigger_stops_after_resource_role_downgrade(
    mocker,
    allow_live_resource_access,
):
    allow_live_resource_access.return_value = False
    mocker.patch.object(
        ingress_router,
        "get_graph",
        new_callable=AsyncMock,
        return_value=_make_trigger_graph(),
    )
    add_exec = mocker.patch.object(
        ingress_router,
        "add_graph_execution",
        new_callable=AsyncMock,
    )
    preset = MagicMock(
        id="preset-1",
        user_id=USER_ID,
        is_active=True,
        expert_id=None,
        organization_id="org-1",
        team_id="team-1",
        graph_id="graph-1",
        graph_version=1,
        inputs={},
        credentials={},
    )
    webhook = _make_webhook(
        ProviderName.GITHUB,
        organization_id="org-1",
        team_id="team-1",
    )

    await ingress_router._execute_webhook_preset_trigger(
        preset,
        webhook,
        WEBHOOK_ID,
        "pull_request",
        {},
    )

    allow_live_resource_access.assert_awaited_once_with(
        USER_ID,
        "org-1",
        "team-1",
        "execute",
    )
    add_exec.assert_not_awaited()


async def test_legacy_marketplace_preset_uses_unique_consumer_wrapper_tenant(mocker):
    mocker.patch.object(
        ingress_router,
        "get_graph",
        new_callable=AsyncMock,
        return_value=_make_trigger_graph(),
    )
    add_exec = mocker.patch.object(
        ingress_router,
        "add_graph_execution",
        new_callable=AsyncMock,
    )
    wrapper_lookup = AsyncMock(
        return_value=[MagicMock(organizationId="consumer-org", teamId="consumer-team")]
    )
    mocker.patch.object(
        ingress_router.PrismaLibraryAgent,
        "prisma",
        return_value=MagicMock(find_many=wrapper_lookup),
    )
    preset = MagicMock(
        id="preset-legacy",
        user_id=USER_ID,
        is_active=True,
        expert_id=None,
        organization_id=None,
        team_id=None,
        graph_id="marketplace-graph",
        graph_version=1,
        inputs={},
        credentials={},
    )

    await ingress_router._execute_webhook_preset_trigger(
        preset,
        _make_webhook(ProviderName.GITHUB),
        WEBHOOK_ID,
        "pull_request",
        {},
    )

    add_exec.assert_awaited_once()
    assert add_exec.await_args.kwargs["organization_id"] == "consumer-org"
    assert add_exec.await_args.kwargs["team_id"] == "consumer-team"


async def test_legacy_marketplace_preset_fails_closed_when_wrappers_are_ambiguous(
    mocker,
):
    mocker.patch.object(
        ingress_router,
        "get_graph",
        new_callable=AsyncMock,
        return_value=_make_trigger_graph(),
    )
    add_exec = mocker.patch.object(
        ingress_router,
        "add_graph_execution",
        new_callable=AsyncMock,
    )
    mocker.patch.object(
        ingress_router.PrismaLibraryAgent,
        "prisma",
        return_value=MagicMock(
            find_many=AsyncMock(
                return_value=[
                    MagicMock(organizationId="consumer-org", teamId="team-a"),
                    MagicMock(organizationId="consumer-org", teamId="team-b"),
                ]
            )
        ),
    )
    preset = MagicMock(
        id="preset-legacy",
        user_id=USER_ID,
        is_active=True,
        expert_id=None,
        organization_id=None,
        team_id=None,
        graph_id="marketplace-graph",
        graph_version=1,
        inputs={},
        credentials={},
    )

    await ingress_router._execute_webhook_preset_trigger(
        preset,
        _make_webhook(ProviderName.GITHUB),
        WEBHOOK_ID,
        "pull_request",
        {},
    )

    add_exec.assert_not_awaited()


@pytest.mark.parametrize("paywalled", [True, False])
def test_a_webhook_runs_only_for_an_owner_with_a_plan(paywalled: bool, request):
    if paywalled:
        request.getfixturevalue("paywalled_user")
    node = MagicMock()
    node.input_default = {}
    webhook = _make_webhook(ProviderName("generic_webhook"), triggered_nodes=[node])
    patches = _patch_ingress(webhook) + [
        patch(
            "backend.api.features.integrations.router.get_webhook_manager",
            return_value=_manager(webhook.provider),
        )
    ]
    with ExitStack() as stack:
        _, _, publish, reward, run_node, *_ = [stack.enter_context(p) for p in patches]
        resp = _post("generic_webhook")

    assert resp.status_code == 200, resp.text
    expected = 0 if paywalled else 1
    assert publish.await_count == reward.await_count == run_node.await_count
    assert run_node.await_count == expected


@pytest.mark.parametrize("paywalled", [True, False])
def test_a_triggered_preset_runs_only_for_an_owner_with_a_plan(
    paywalled: bool, request
):
    """A paywalled owner's delivery stops before the preset runs; an allowed one
    reaches it with the graph inputs and the nested trigger config apart."""
    if paywalled:
        request.getfixturevalue("paywalled_user")
    preset = _make_expert_preset()
    preset.expert_id = None
    preset.inputs = {"count": 3, "_node_input_mask_trigger": {"constants": {"k": 1}}}
    webhook = _make_webhook(ProviderName("generic_webhook"), triggered_presets=[preset])
    router_path = "backend.api.features.integrations.router"
    with ExitStack() as stack:
        # Every ingress stub but the two trigger runners, so the real preset path runs.
        stubs = _patch_ingress(webhook)
        _, _, publish, reward, *_ = [
            stack.enter_context(p) for p in [*stubs[:4], *stubs[6:]]
        ]
        stack.enter_context(
            patch(
                f"{router_path}.get_webhook_manager",
                return_value=_manager(webhook.provider),
            )
        )
        stack.enter_context(
            patch(
                f"{router_path}.get_graph",
                AsyncMock(return_value=_make_trigger_graph()),
            )
        )
        add_exec = stack.enter_context(
            patch(f"{router_path}.add_graph_execution", AsyncMock())
        )
        resp = _post("generic_webhook", body=b'{"event": "push"}')

    assert resp.status_code == 200, resp.text
    if paywalled:
        publish.assert_not_awaited()
        reward.assert_not_awaited()
        add_exec.assert_not_awaited()
        return
    add_exec.assert_awaited_once()
    assert add_exec.await_args.kwargs["inputs"] == {"count": 3}
    assert add_exec.await_args.kwargs["nodes_input_masks"] == {
        "trigger-node": {"constants": {"k": 1}, "payload": {"event": "push"}}
    }


def test_a_banned_owners_delivery_is_acknowledged_and_dropped():
    """200, so the provider doesn't retry; nothing is published or run."""
    from backend.api.features.integrations import router as ingress_router

    webhook = _make_webhook(ProviderName.COMPASS, triggered_nodes=[MagicMock()])
    publish, onboarding, node_trigger = AsyncMock(), AsyncMock(), AsyncMock()
    with ExitStack() as stack:
        for p in _patch_ingress(webhook) + [
            patch.object(
                ingress_router,
                "get_webhook_manager",
                return_value=_manager(ProviderName.COMPASS),
            ),
            patch.object(
                ingress_router, "is_user_refused", AsyncMock(return_value=True)
            ),
            patch.object(ingress_router, "publish_webhook_event", publish),
            patch.object(ingress_router, "complete_onboarding_step", onboarding),
            patch.object(ingress_router, "_execute_webhook_node_trigger", node_trigger),
        ]:
            stack.enter_context(p)
        resp = _post("compass")

    assert resp.status_code == 200
    publish.assert_not_awaited()
    onboarding.assert_not_awaited()
    node_trigger.assert_not_called()


@pytest.mark.parametrize("provider", ["someotherprovider", "slack"])
def test_a_provider_without_webhooks_is_answered_like_an_unknown_webhook(provider):
    """Even if a row names that provider: no manager exists to verify it."""
    with patch(
        "backend.api.features.integrations.router.get_webhook",
        AsyncMock(
            side_effect=NotFoundError(
                f"Webhook #{mask_credential(WEBHOOK_ID)} not found"
            )
        ),
    ):
        unknown_webhook = _post("github")
    with ExitStack() as stack:
        for p in _patch_ingress(_make_webhook(ProviderName(provider))):
            stack.enter_context(p)
        no_webhooks = _post(provider)

    assert unknown_webhook.status_code == no_webhooks.status_code == 404
    assert no_webhooks.json() == unknown_webhook.json()


@FAILING_REWARDS
def test_a_delivery_starts_its_run_when_the_reward_fails(mocker, failing):
    """The event is published by then, so failing here would skip the run, and
    have the provider deliver, and us publish, the event again."""
    broken = fail_onboarding_reward(mocker, failing)
    node = MagicMock()
    node.input_default = {}
    webhook = _make_webhook(ProviderName("generic_webhook"), triggered_nodes=[node])
    with ExitStack() as stack:
        for p in _patch_ingress(webhook) + _stub_registry(_manager(webhook.provider)):
            stack.enter_context(p)
        run_node = AsyncMock()
        for name, value in {
            "complete_onboarding_step": complete_onboarding_step,
            "_execute_webhook_node_trigger": run_node,
        }.items():
            stack.enter_context(patch.object(ingress_router, name, value))
        resp = _post("generic_webhook")

    assert resp.status_code == 200, resp.text
    broken.assert_awaited()
    run_node.assert_awaited_once()
