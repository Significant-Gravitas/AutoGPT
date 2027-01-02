"""Tests for Graphiti client management — derive_group_id and evict_client."""

import asyncio
import threading
from unittest.mock import AsyncMock, MagicMock

import pytest

from backend.copilot.config import ChatConfig

from . import client as client_mod
from . import falkordb_driver
from .client import (
    derive_group_id,
    derive_memory_group_id,
    derive_memory_scope_key,
    derive_org_group_id,
    derive_team_group_id,
    evict_client,
    make_flex_graphiti_client,
)


class TestDeriveGroupId:
    def test_empty_user_id_raises(self) -> None:
        with pytest.raises(ValueError, match="non-empty"):
            derive_group_id("")

    def test_all_invalid_chars_raises(self) -> None:
        with pytest.raises(ValueError, match="empty group_id after sanitization"):
            derive_group_id("!!!")

    def test_user_id_with_stripped_chars_raises(self) -> None:
        with pytest.raises(ValueError, match="invalid characters"):
            derive_group_id("abc.def")

    def test_valid_uuid_passthrough(self) -> None:
        uid = "883cc9da-fe37-4863-839b-acba022bf3ef"
        result = derive_group_id(uid)
        assert result == f"user_{uid}"

    def test_simple_alphanumeric_id(self) -> None:
        result = derive_group_id("user123")
        assert result == "user_user123"

    def test_hyphens_and_underscores_allowed(self) -> None:
        result = derive_group_id("a-b_c")
        assert result == "user_a-b_c"


class TestDeriveMemoryGroupId:
    def test_autopilot_preserves_exact_legacy_namespace(self) -> None:
        user_id = "883cc9da-fe37-4863-839b-acba022bf3ef"

        assert derive_memory_group_id(user_id) == derive_group_id(user_id)
        assert derive_memory_group_id(user_id) == f"user_{user_id}"

    def test_experts_get_distinct_private_namespaces(self) -> None:
        first = derive_memory_group_id("user-1", "expert-1")
        second = derive_memory_group_id("user-1", "expert-2")

        assert first.startswith("expert_")
        assert second.startswith("expert_")
        assert first != second
        assert len(first) <= 128

    def test_same_expert_keeps_namespace_across_callers(self) -> None:
        assert derive_memory_group_id("user-1", "expert-1") == derive_memory_group_id(
            "user-2", "expert-1"
        )

    def test_different_experts_remain_distinct_across_callers(self) -> None:
        assert derive_memory_group_id("user-1", "expert-1") != derive_memory_group_id(
            "user-2", "expert-2"
        )

    def test_expert_namespace_still_validates_caller_id(self) -> None:
        with pytest.raises(ValueError, match="invalid characters"):
            derive_memory_group_id("user.with.dots", "expert-1")

    def test_expert_namespace_is_deterministic(self) -> None:
        assert derive_memory_group_id("user-1", "expert-1") == derive_memory_group_id(
            "user-1", "expert-1"
        )

    def test_long_valid_expert_id_is_hashed_without_truncation(self) -> None:
        expert_id = "expert_" + "a" * 256

        result = derive_memory_group_id("user-1", expert_id)

        assert result.startswith("expert_")
        assert len(result) == len("expert_") + 64

    def test_empty_expert_id_raises(self) -> None:
        with pytest.raises(ValueError, match="expert_id must be non-empty"):
            derive_memory_group_id("user-1", "")

    def test_invalid_expert_id_raises(self) -> None:
        with pytest.raises(ValueError, match="invalid characters"):
            derive_memory_group_id("user-1", "expert.with.dots")

    def test_internal_scope_key_preserves_legacy_autopilot_key(self) -> None:
        assert derive_memory_scope_key("user-1") == "user-1"

    def test_internal_scope_key_validates_autopilot_user_id(self) -> None:
        with pytest.raises(ValueError, match="invalid characters"):
            derive_memory_scope_key("user.with.dots")

    def test_internal_scope_key_uses_expert_namespace_for_experts(self) -> None:
        assert derive_memory_scope_key("user-1", "expert-1") == derive_memory_group_id(
            "user-1", "expert-1"
        )


class TestDeriveTeamGroupId:
    """Team-tier derivation shares the personal sanitization contract but
    carries a distinct ``team_`` prefix so team and personal namespaces
    can never collide."""

    def test_prefixes_with_team(self) -> None:
        assert derive_team_group_id("team123") == "team_team123"

    def test_uuid_passthrough(self) -> None:
        tid = "883cc9da-fe37-4863-839b-acba022bf3ef"
        assert derive_team_group_id(tid) == f"team_{tid}"

    def test_empty_raises(self) -> None:
        with pytest.raises(ValueError, match="non-empty"):
            derive_team_group_id("")

    def test_invalid_chars_raise(self) -> None:
        with pytest.raises(ValueError, match="invalid characters"):
            derive_team_group_id("team.evil")

    def test_distinct_namespace_from_personal(self) -> None:
        # Same raw id → different group_ids across tiers (no collision).
        raw = "collide"
        assert derive_team_group_id(raw) != derive_group_id(raw)
        assert derive_team_group_id(raw) != derive_org_group_id(raw)


class TestDeriveOrgGroupId:
    def test_prefixes_with_org(self) -> None:
        assert derive_org_group_id("org123") == "org_org123"

    def test_uuid_passthrough(self) -> None:
        oid = "883cc9da-fe37-4863-839b-acba022bf3ef"
        assert derive_org_group_id(oid) == f"org_{oid}"

    def test_empty_raises(self) -> None:
        with pytest.raises(ValueError, match="non-empty"):
            derive_org_group_id("")

    def test_all_invalid_chars_raise(self) -> None:
        with pytest.raises(ValueError, match="empty group_id after sanitization"):
            derive_org_group_id("!!!")


class _Builds:
    """Stands in for ``_new_graphiti_client``, which runs on the connect
    pool: counts builds, notes their thread, and can hold one until
    released or fail it."""

    def __init__(self) -> None:
        self.threads: list[int] = []
        self.release = threading.Event()
        self.hold = False
        self.fail: Exception | None = None

    def __call__(self, group_id: str) -> MagicMock:
        self.threads.append(threading.get_ident())
        if self.hold:
            self.release.wait(timeout=10)
        if self.fail is not None:
            error, self.fail = self.fail, None
            raise error
        return MagicMock(name=group_id)


class TestGetGraphitiClient:
    """A cache miss builds the group's client once, in a task of its own,
    on the connect pool rather than the event loop."""

    @pytest.fixture
    def builds(self, monkeypatch: pytest.MonkeyPatch):
        builds = _Builds()
        monkeypatch.setattr(client_mod, "_new_graphiti_client", builds)
        yield builds
        builds.release.set()

    @pytest.mark.asyncio
    async def test_the_client_is_built_off_the_event_loop(self, builds) -> None:
        built = await client_mod.get_graphiti_client("user_a")

        assert builds.threads and builds.threads[0] != threading.get_ident()
        assert await client_mod.get_graphiti_client("user_a") is built
        assert len(builds.threads) == 1

    @pytest.mark.asyncio
    async def test_concurrent_misses_share_one_build(self, builds) -> None:
        builds.hold = True
        first = asyncio.create_task(client_mod.get_graphiti_client("user_a"))
        second = asyncio.create_task(client_mod.get_graphiti_client("user_a"))
        await asyncio.sleep(0.05)
        builds.release.set()

        assert await first is await second
        assert len(builds.threads) == 1

    @pytest.mark.asyncio
    async def test_a_slow_build_does_not_hold_up_other_groups(self, builds) -> None:
        builds.hold = True
        stuck = asyncio.create_task(client_mod.get_graphiti_client("user_slow"))
        await asyncio.sleep(0.05)
        builds.hold = False

        other = await asyncio.wait_for(
            client_mod.get_graphiti_client("user_fast"), timeout=5
        )

        assert other is not None and not stuck.done()
        builds.release.set()
        await stuck

    @pytest.mark.asyncio
    async def test_a_caller_that_stops_waiting_leaves_the_build_to_finish(
        self, builds
    ) -> None:
        """A cancelled warm-context refresh must not cancel the build: the
        client it was building serves the next turn."""
        builds.hold = True
        waiter = asyncio.create_task(client_mod.get_graphiti_client("user_a"))
        await asyncio.sleep(0.05)
        waiter.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiter
        build = client_mod._get_loop_state().building["user_a"]
        builds.release.set()
        await build

        assert client_mod._get_loop_state().cache["user_a"] is build.result()
        assert await client_mod.get_graphiti_client("user_a") is build.result()
        assert len(builds.threads) == 1

    @pytest.mark.asyncio
    async def test_a_failed_build_is_retried_by_the_next_call(self, builds) -> None:
        builds.fail = ConnectionError("falkordb down")

        with pytest.raises(ConnectionError):
            await client_mod.get_graphiti_client("user_a")
        await asyncio.sleep(0)
        assert "user_a" not in client_mod._get_loop_state().building

        assert await client_mod.get_graphiti_client("user_a") is not None
        assert len(builds.threads) == 2


class TestEvictClient:
    @pytest.mark.asyncio
    async def test_evict_nonexistent_group_id_does_not_raise(self) -> None:
        await evict_client("no-such-group-id")


class TestHyphenInGroupIdRegression:
    """Regression coverage for upstream Graphiti issue #1483.

    `AutoGPTFalkorDriver.build_fulltext_query` interpolates the group_id
    into a Redisearch tag filter as ``(@group_id:user_abc-def)``. In
    Redisearch query syntax ``-`` means NOT — so the literal hyphen
    inside a UUID-derived group_id is interpreted as a negation, which
    causes silent search misses on every user whose UUID contains
    hyphens (i.e. every user).

    Upstream tracking: https://github.com/getzep/graphiti/issues/1483

    The xfail test below documents what we *want* the contract to be.
    Once upstream resolves the bug — or we mitigate locally by
    converting hyphens to underscores in ``derive_group_id`` — flip
    the marker off and the regression suite catches a re-introduction.
    """

    def test_derive_group_id_preserves_hyphens(self) -> None:
        """Sanity check: hyphenated UUIDs round-trip through derivation."""
        uid = "a1b2c3d4-e5f6-7890-1234-567890abcdef"
        result = derive_group_id(uid)
        assert result == f"user_{uid}"
        assert "-" in result

    @pytest.mark.xfail(
        reason=(
            "Graphiti #1483: AutoGPTFalkorDriver.build_fulltext_query produces a "
            "Redisearch tag filter that interprets hyphens in the group_id as NOT. "
            "Mitigation deferred — either upstream fix or sanitize in derive_group_id."
        ),
        strict=False,
    )
    def test_build_fulltext_query_escapes_hyphens_in_group_id(self) -> None:
        from .falkordb_driver import AutoGPTFalkorDriver

        # Instantiate without connecting — we only need build_fulltext_query.
        driver = AutoGPTFalkorDriver.__new__(AutoGPTFalkorDriver)
        result = driver.build_fulltext_query(
            query="alice",
            group_ids=["user_a1b2c3d4-e5f6-7890-1234-567890abcdef"],
        )

        # The contract we want: hyphens are escaped (Redisearch backtick
        # form) or otherwise rendered safe for tag-filter matching.
        # Today's output is the raw interpolation, which Redisearch treats
        # as a NOT — hence xfail.
        # Acceptable forms include backtick-escaped values
        #   (@group_id:`user_…-…`)
        # or substituting hyphens with underscores in the filter.
        unsafe_pattern = "user_a1b2c3d4-e5f6-7890"  # raw hyphenated form
        assert unsafe_pattern not in result, (
            "Hyphenated group_id is interpolated raw into the Redisearch tag "
            "filter — Redisearch treats `-` as NOT, causing silent search misses."
        )


def _patch_chat_cfg(monkeypatch: pytest.MonkeyPatch, cfg: ChatConfig) -> None:
    """Swap the ``copilot.sdk.env.config`` singleton for a per-test
    transport. Mirrors the pattern used by ``transport_routing_test``
    and ``graphiti.config_test``."""
    from backend.copilot.sdk import env

    monkeypatch.setattr(env, "config", cfg)


class TestMakeFlexGraphitiClient:
    """The flex client is the seam where transport identity actually
    matters at runtime — the OpenAI ``service_tier="flex"`` parameter
    delivers a ~50% discount via OpenRouter's pass-through but blows
    up against Ollama (no Responses API). Pin the transport gate so a
    local install doesn't 404 on its weekly community rebuild."""

    @pytest.mark.asyncio
    async def test_returns_regular_openaiclient_when_flex_unsupported(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """``CHAT_USE_LOCAL=true`` → ``transport.supports_flex_tier``
        is False → fall back to the cached non-flex client so the
        rebuild runs at sync price instead of 404-ing."""
        _patch_chat_cfg(
            monkeypatch,
            ChatConfig(
                use_local=True,
                api_key="ollama-placeholder",
                base_url="http://localhost:11434/v1",
            ),
        )
        # The memory provider is env-driven; a developer shell with
        # GRAPHITI_LLM_PROVIDER=anthropic would skip the transport check below.
        monkeypatch.setattr(
            "backend.copilot.graphiti.client.graphiti_config.llm_provider",
            "openai_compatible",
        )
        captured: dict = {}

        def _fake_build_graphiti(
            group_id: str,
            llm_client,
            *,
            graph_driver,
            scope=None,
            execution_path="sync",
        ):
            captured["llm_client"] = llm_client
            captured["group_id"] = group_id
            captured["graph_driver"] = graph_driver
            captured["execution_path"] = execution_path
            return MagicMock(name="fake-graphiti")

        # Both clients have heavy constructor side effects (network
        # connection, validator runs); patch them to lightweight
        # sentinels so we can inspect which one was instantiated.
        flex_sentinel = MagicMock(name="FlexOpenAIClient")
        regular_sentinel = MagicMock(name="OpenAIClient")
        monkeypatch.setattr(client_mod, "_build_graphiti", _fake_build_graphiti)
        monkeypatch.setattr(
            client_mod, "_build_llm_config", lambda: MagicMock(name="LLMConfig")
        )
        driver = MagicMock(name="driver")
        monkeypatch.setattr(
            falkordb_driver, "connect_driver", AsyncMock(return_value=driver)
        )

        # ``make_flex_graphiti_client`` imports both classes lazily;
        # patch them on their actual modules so the import inside the
        # function picks up the sentinel.
        from . import flex_client as flex_module
        from . import llm_client as llm_module

        monkeypatch.setattr(flex_module, "FlexOpenAIClient", flex_sentinel)
        monkeypatch.setattr(llm_module, "GraphitiOpenAIClient", regular_sentinel)

        await make_flex_graphiti_client("user_abc")

        # The regular (non-flex) client was constructed.
        assert regular_sentinel.called, "expected fallback to regular OpenAIClient"
        assert (
            not flex_sentinel.called
        ), "flex client must not be constructed under local transport"
        # And the constructed instance was passed into _build_graphiti, on a
        # driver built off the event loop.
        assert captured["llm_client"] is regular_sentinel.return_value
        assert captured["graph_driver"] is driver

    @pytest.mark.asyncio
    async def test_returns_flex_client_when_transport_supports_flex(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """OpenRouter transport keeps the flex tier — the gate only
        kicks in for non-flex-capable transports."""
        _patch_chat_cfg(
            monkeypatch,
            ChatConfig(
                use_openrouter=True,
                use_claude_code_subscription=False,
                use_local=False,
                api_key="or-key",
                base_url="https://openrouter.ai/api/v1",
            ),
        )
        # The memory provider is env-driven; a developer shell with
        # GRAPHITI_LLM_PROVIDER=anthropic would skip the transport check below.
        monkeypatch.setattr(
            "backend.copilot.graphiti.client.graphiti_config.llm_provider",
            "openai_compatible",
        )
        captured: dict = {}

        def _fake_build_graphiti(
            group_id: str,
            llm_client,
            *,
            graph_driver,
            scope=None,
            execution_path="sync",
        ):
            captured["llm_client"] = llm_client
            captured["execution_path"] = execution_path
            return MagicMock(name="fake-graphiti")

        flex_sentinel = MagicMock(name="FlexOpenAIClient")
        regular_sentinel = MagicMock(name="OpenAIClient")
        monkeypatch.setattr(client_mod, "_build_graphiti", _fake_build_graphiti)
        monkeypatch.setattr(
            client_mod, "_build_llm_config", lambda: MagicMock(name="LLMConfig")
        )
        driver = MagicMock(name="driver")
        monkeypatch.setattr(
            falkordb_driver, "connect_driver", AsyncMock(return_value=driver)
        )

        from . import flex_client as flex_module
        from . import llm_client as llm_module

        monkeypatch.setattr(flex_module, "FlexOpenAIClient", flex_sentinel)
        monkeypatch.setattr(llm_module, "GraphitiOpenAIClient", regular_sentinel)

        await make_flex_graphiti_client("user_abc")

        assert flex_sentinel.called, "expected FlexOpenAIClient under openrouter"
        assert not regular_sentinel.called
        assert captured["llm_client"] is flex_sentinel.return_value
        assert captured["execution_path"] == "flex"


class TestAnthropicProvider:
    """``llm_provider="anthropic"`` builds the native Anthropic extraction
    client and the score-based reranker; the default builds the OpenAI ones."""

    @staticmethod
    def _use(monkeypatch: pytest.MonkeyPatch, **kwargs) -> None:
        from .config import GraphitiConfig
        from .models import DEFAULT_LLM_MODEL

        pinned = {
            "llm_api_key": "k",
            "llm_provider": "openai_compatible",
            "llm_model": DEFAULT_LLM_MODEL,
            "reranker_model": DEFAULT_LLM_MODEL,
            "embedder_model": "text-embedding-3-small",
            "embedder_api_key": "k",
        }
        pinned.update(kwargs)
        monkeypatch.setattr(client_mod, "graphiti_config", GraphitiConfig(**pinned))

    def test_anthropic_provider_builds_the_native_client(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from graphiti_core.llm_client.anthropic_client import AnthropicClient

        self._use(monkeypatch, llm_provider="anthropic")
        llm = client_mod._new_llm_client()
        assert isinstance(llm, AnthropicClient)
        assert llm.model == "claude-haiku-4-5"

    def test_default_provider_builds_the_openai_client(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from .llm_client import GraphitiOpenAIClient

        self._use(monkeypatch)
        assert isinstance(client_mod._new_llm_client(), GraphitiOpenAIClient)

    @pytest.mark.parametrize(
        ("provider", "reranker"),
        [
            ("anthropic", "AnthropicRerankerClient"),
            ("openai_compatible", "CompatOpenAIRerankerClient"),
        ],
    )
    def test_reranker_follows_the_provider(
        self, monkeypatch: pytest.MonkeyPatch, provider: str, reranker: str
    ) -> None:
        import graphiti_core

        self._use(monkeypatch, llm_provider=provider)
        fake_graphiti = MagicMock(name="Graphiti")
        monkeypatch.setattr(graphiti_core, "Graphiti", fake_graphiti)
        client_mod._build_graphiti(
            "g",
            MagicMock(name="llm"),
            graph_driver=MagicMock(),
            embedder=MagicMock(),
        )
        cross_encoder = fake_graphiti.call_args.kwargs["cross_encoder"]
        assert type(cross_encoder).__name__ == reranker

    @pytest.mark.asyncio
    async def test_flex_rebuild_uses_the_regular_anthropic_client(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Anthropic has no flex tier, so the nightly rebuild must not build
        the OpenAI flex client."""
        self._use(monkeypatch, llm_provider="anthropic")
        captured: dict = {}

        def _fake_build_graphiti(
            group_id: str,
            llm_client,
            *,
            graph_driver,
            scope=None,
            execution_path="sync",
        ):
            captured["llm_client"] = llm_client
            captured["execution_path"] = execution_path
            return MagicMock(name="fake-graphiti")

        flex_sentinel = MagicMock(name="FlexOpenAIClient")
        monkeypatch.setattr(client_mod, "_build_graphiti", _fake_build_graphiti)
        monkeypatch.setattr(
            falkordb_driver, "connect_driver", AsyncMock(return_value=MagicMock())
        )
        from . import flex_client as flex_module

        monkeypatch.setattr(flex_module, "FlexOpenAIClient", flex_sentinel)

        await make_flex_graphiti_client("user_abc")

        from graphiti_core.llm_client.anthropic_client import AnthropicClient

        assert isinstance(captured["llm_client"], AnthropicClient)
        assert not flex_sentinel.called
