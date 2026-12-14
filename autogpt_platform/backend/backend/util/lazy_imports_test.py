"""Tests for cross-platform lazy import boundaries and startup memory hygiene."""

from __future__ import annotations

import multiprocessing
import subprocess
import sys
import threading
import types
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

import backend.db as db_mod
import backend.executor.batch_executor as be
import backend.util.process as process_mod


class _FakeDbManagerModule(types.ModuleType):
    DatabaseManager: Any

    def __init__(self, manager_cls: Any) -> None:
        super().__init__("backend.data.db_manager")
        self.DatabaseManager = manager_cls


def _run_python_in_clean_subprocess(code: str, *, timeout: int = 120) -> None:
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
        timeout=timeout,
    )
    assert result.returncode == 0, (
        f"Subprocess failed (exit {result.returncode}):\n"
        f"STDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
    )


def test_db_main_starts_swap_before_importing_db_manager() -> None:
    events: list[str] = []

    class FakeSwap:
        def set_log_level(self, level: str) -> "FakeSwap":
            events.append(f"swap.log:{level}")
            return self

        def start(self, background: bool = False) -> int:
            events.append(f"swap.start:{background}")
            return 123

        def stop(self) -> None:
            events.append("swap.stop")

    class FakeDatabaseManager:
        def __init__(self) -> None:
            events.append("db_manager.init")

    fake_db_manager_mod = _FakeDbManagerModule(FakeDatabaseManager)

    def fake_import_module(name: str, package: str | None = None) -> types.ModuleType:
        events.append(f"import:{name}")
        assert name == "backend.data.db_manager"
        return fake_db_manager_mod

    with (
        patch.object(db_mod, "SwapCredentialService", return_value=FakeSwap()),
        patch.object(
            db_mod,
            "run_processes",
            side_effect=lambda *procs: events.append(
                f"run_processes:{[type(p).__name__ for p in procs]}"
            ),
        ),
        patch.object(
            multiprocessing, "get_all_start_methods", return_value=["forkserver"]
        ),
        patch.object(
            multiprocessing,
            "set_forkserver_preload",
            side_effect=lambda mods: events.append(f"preload:{mods}"),
        ),
        patch.object(db_mod.importlib, "import_module", side_effect=fake_import_module),
    ):
        db_mod.main()

    assert events == [
        "preload:[]",
        "swap.log:warning",
        "swap.start:True",
        "import:backend.data.db_manager",
        "db_manager.init",
        "run_processes:['FakeDatabaseManager']",
        "swap.stop",
    ]


def test_db_main_skips_forkserver_preload_on_spawn_only_platforms() -> None:
    stopped = False

    class FakeSwap:
        def set_log_level(self, _level: str) -> "FakeSwap":
            return self

        def start(self, background: bool = False) -> int:
            return 1

        def stop(self) -> None:
            nonlocal stopped
            stopped = True

    fake_db_manager_mod = _FakeDbManagerModule(MagicMock())

    with (
        patch.object(db_mod, "SwapCredentialService", return_value=FakeSwap()),
        patch.object(db_mod, "run_processes", side_effect=RuntimeError("boom")),
        patch.object(multiprocessing, "get_all_start_methods", return_value=["spawn"]),
        patch.object(multiprocessing, "set_forkserver_preload") as mock_preload,
        patch.dict(sys.modules, {"backend.data.db_manager": fake_db_manager_mod}),
    ):
        with pytest.raises(RuntimeError, match="boom"):
            db_mod.main()

    mock_preload.assert_not_called()
    assert stopped is True


def test_trim_glibc_heap_is_noop_off_linux() -> None:
    with (
        patch.object(process_mod.sys, "platform", "win32"),
        patch.object(process_mod.ctypes, "CDLL") as mock_cdll,
    ):
        process_mod._trim_glibc_heap()
        mock_cdll.assert_not_called()


def test_trim_glibc_heap_calls_malloc_trim_and_swallows_missing_libc() -> None:
    fake_libc = MagicMock()
    with (
        patch.object(process_mod.sys, "platform", "linux"),
        patch.object(process_mod.ctypes, "CDLL", return_value=fake_libc),
    ):
        process_mod._trim_glibc_heap()
    fake_libc.malloc_trim.assert_called_once_with(0)

    with (
        patch.object(process_mod.sys, "platform", "linux"),
        patch.object(process_mod.ctypes, "CDLL", side_effect=OSError("musl")),
    ):
        process_mod._trim_glibc_heap()


def test_executor_package_lazily_exports_manager_and_scheduler() -> None:
    _run_python_in_clean_subprocess(
        """
import sys
import backend.executor
assert "backend.executor.manager" not in sys.modules
assert "backend.executor.scheduler" not in sys.modules
assert "ExecutionManager" in dir(backend.executor)
assert "Scheduler" in dir(backend.executor)

manager_cls = backend.executor.ExecutionManager
scheduler_cls = backend.executor.Scheduler
from backend.executor.manager import ExecutionManager
from backend.executor.scheduler import Scheduler
assert manager_cls is ExecutionManager
assert scheduler_cls is Scheduler
"""
    )


@pytest.mark.asyncio
async def test_batch_executor_defers_bootstrap_until_pending_entry_exists() -> None:
    shutdown = threading.Event()
    bootstrap_calls = 0
    walk_calls = 0
    poll_count = 0

    async def fake_list_pending():
        nonlocal poll_count
        poll_count += 1
        if poll_count == 1:
            return []
        return [MagicMock()]

    def fake_bootstrap() -> None:
        nonlocal bootstrap_calls
        bootstrap_calls += 1

    async def fake_walk_once(*, api_key_for):
        nonlocal walk_calls
        walk_calls += 1
        shutdown.set()

    with (
        patch.object(be, "list_pending", side_effect=fake_list_pending),
        patch.object(be, "_bootstrap_callbacks", side_effect=fake_bootstrap),
        patch.object(be, "walk_once", side_effect=fake_walk_once),
        patch.object(be, "WALK_INTERVAL_SECONDS", 0),
    ):
        await be._loop_forever(shutdown)

    assert poll_count == 2
    assert bootstrap_calls == 1
    assert walk_calls == 1


def test_file_content_parser_skips_eager_pyarrow_and_openpyxl_imports() -> None:
    _run_python_in_clean_subprocess(
        """
import sys
from backend.util import file_content_parser as fcp
assert "pyarrow" not in sys.modules
assert "openpyxl" not in sys.modules
assert fcp.is_parse_exception(ValueError("bad"))
assert not fcp.is_parse_exception(RuntimeError("unexpected"))
assert not fcp.is_parse_exception(MemoryError("plain oom"))

class FakeArrowException(Exception):
    pass

class FakeArrowMemoryError(FakeArrowException, MemoryError):
    pass

fake_pa = type(sys)("pyarrow")
fake_pa.ArrowException = FakeArrowException
sys.modules["pyarrow"] = fake_pa
assert fcp.is_parse_exception(FakeArrowException("corrupt"))
assert fcp.is_parse_exception(FakeArrowMemoryError("arrow oom"))

# Non-strict mode catches ArrowException but still propagates MemoryError.
fcp._BINARY_PARSERS["parquet"] = lambda _b: (_ for _ in ()).throw(FakeArrowException("corrupt"))
assert fcp.parse_file_content(b"raw", "parquet", strict=False) == b"raw"

fcp._BINARY_PARSERS["parquet"] = lambda _b: (_ for _ in ()).throw(FakeArrowMemoryError("oom"))
try:
    fcp.parse_file_content(b"raw", "parquet", strict=False)
    raise AssertionError("MemoryError should have propagated")
except MemoryError:
    pass
"""
    )


def test_store_image_gen_skips_eager_replicate_and_numpy_imports() -> None:
    _run_python_in_clean_subprocess(
        """
import sys
import backend.api.features.store.image_gen as image_gen
assert "replicate" not in sys.modules
assert "numpy" not in sys.modules
assert hasattr(image_gen, "ReplicateClient")
"""
    )


def test_copilot_tools_leaf_import_skips_eager_registry_load() -> None:
    _run_python_in_clean_subprocess(
        """
import sys
from backend.copilot.tools.models import ErrorResponse
assert ErrorResponse is not None
assert "backend.copilot.tools.bash_exec" not in sys.modules
assert "backend.copilot.tools.graphiti_search" not in sys.modules
assert "backend.copilot.tools.agent_browser" not in sys.modules

# Accessing the capability registry triggers lazy configuration without deadlocking.
from backend.copilot.capabilities.registry import configured_tool
assert configured_tool("find_agent") is not None
import backend.copilot.tools as tools
assert "find_agent" in tools.TOOL_REGISTRY
assert tools.find_agent_tool is tools.TOOL_REGISTRY["find_agent"]
assert tools.run_agent_tool is tools.TOOL_REGISTRY["run_agent"]
"""
    )


def test_copilot_tools_wildcard_import_binds_lazy_exports() -> None:
    _run_python_in_clean_subprocess(
        """
ns = {}
exec("from backend.copilot.tools import *", ns)
for name in ("TOOL_REGISTRY", "DEFERRED_TOOL_NAMES", "find_agent_tool", "run_agent_tool"):
    assert name in ns, f"{name} missing from wildcard import"
assert ns["find_agent_tool"] is ns["TOOL_REGISTRY"]["find_agent"]
assert ns["run_agent_tool"] is ns["TOOL_REGISTRY"]["run_agent"]
"""
    )


def test_cold_start_concurrent_tools_and_capability_registry_no_deadlock() -> None:
    _run_python_in_clean_subprocess(
        """
import threading
import backend.copilot.capabilities.registry as cap_reg
import backend.copilot.tools as tools_mod

imports_done = threading.Event()
barrier = threading.Barrier(2)
orig_configure = cap_reg.configure_tools
orig_ensure_cfg = cap_reg._ensure_tools_configured
orig_ensure = tools_mod.ensure_tools_loaded
errors = []

def synced_configure(tools, groups):
    # t1 holds tools._registry_lock here after all tool imports finish and is
    # about to acquire cap_reg._lock. Signal t2 to start now so slow cold
    # imports never count against the barrier timeout.
    imports_done.set()
    barrier.wait(timeout=15)
    return orig_configure(tools, groups)

def synced_ensure_cfg():
    # Under an AB-BA bug where get_registry() held cap_reg._lock while calling
    # _ensure_tools_configured(), t2 would hold cap_reg._lock here and then
    # block on tools._registry_lock -> deterministic deadlock.
    barrier.wait(timeout=15)
    return orig_ensure_cfg()

cap_reg.configure_tools = synced_configure
cap_reg._ensure_tools_configured = synced_ensure_cfg

def run_ensure():
    try:
        orig_ensure()
    except BaseException as exc:
        imports_done.set()
        errors.append(exc)

def run_get_registry():
    try:
        assert imports_done.wait(timeout=90), "Timed out waiting for cold tool imports"
        idx = cap_reg.get_registry()
        assert len(idx) > 0
    except BaseException as exc:
        errors.append(exc)

t1 = threading.Thread(target=run_ensure)
t2 = threading.Thread(target=run_get_registry)
t1.start()
t2.start()
t1.join(timeout=120)
t2.join(timeout=120)
assert not t1.is_alive() and not t2.is_alive(), "Deadlock detected on concurrent cold start"
assert not errors, f"Unexpected errors: {errors}"
""",
        timeout=120,
    )


def test_heavy_sdk_imports_are_deferred_at_module_import_time() -> None:
    _run_python_in_clean_subprocess(
        """
import sys

modules_to_import = [
    "backend.copilot.graphiti.falkordb_driver",
    "backend.copilot.graphiti.falkordb_projection",
    "backend.copilot.graphiti.fact_attributes",
    "backend.copilot.graphiti.recall",
    "backend.copilot.graphiti.context",
    "backend.copilot.graphiti.context_refresh",
    "backend.copilot.graphiti.guarded_writes",
    "backend.copilot.graphiti.ingest",
    "backend.copilot.dream.ratification",
    "backend.copilot.dream.demotions",
    "backend.api.features.experts.avatar_generation",
    "backend.api.features.onboarding_dump.interview_details",
    "backend.copilot.onboarding_interview_details",
    "backend.util.llm.providers",
    "backend.util.llm.conversions",
    "backend.util.llm.prompt_refusal",
    "backend.util.llm.provider_billing",
    "backend.util.llm.request_too_large",
    "backend.copilot.model",
    "backend.copilot.provider_failure",
    "backend.copilot.provider_failure_wording",
    "backend.copilot.service",
    "backend.copilot.baseline.service",
    "backend.copilot.tools.graphiti_forget",
    "backend.copilot.tools.graphiti_search",
    "backend.copilot.tools.web_search",
    "backend.blocks.llm",
    "backend.blocks.llm_errors",
    "backend.blocks.codex",
    "backend.blocks.perplexity",
    "backend.blocks.exa.websets_enrichment",
    "backend.blocks.exa.websets_import_export",
    "backend.blocks.exa.websets_items",
    "backend.blocks.exa.websets_polling",
]
for mod_name in modules_to_import:
    __import__(mod_name)

forbidden = (
    "graphiti_core",
    "neo4j",
    "pandas",
    "pyarrow",
    "google.genai",
    "anthropic",
    "openai",
    "groq",
)
loaded = [name for name in forbidden if name in sys.modules]
assert not loaded, f"Heavy SDKs eagerly imported: {loaded}"

# Cold-state helpers must work without triggering SDK imports.
from backend.copilot.model import ChatMessage, ChatSession
from backend.copilot.provider_failure import classify
from backend.copilot.provider_failure_wording import chatgpt_message
from backend.util.llm.prompt_refusal import is_prompt_refused
from backend.util.llm.provider_billing import is_provider_out_of_credits
from backend.util.llm.request_too_large import is_request_too_large

probe_err = ValueError("not an sdk error")
assert classify(probe_err) is None
assert chatgpt_message(probe_err) is None
assert is_prompt_refused(probe_err) is False
assert is_request_too_large(probe_err) is False
assert is_provider_out_of_credits(probe_err) is False

session = ChatSession.model_construct(
    messages=[
        ChatMessage(role="system", content="hi"),
        ChatMessage(role="user", content="hello"),
        ChatMessage(
            role="assistant",
            content="calling",
            tool_calls=[
                {"id": "tc1", "type": "function", "function": {"name": "f", "arguments": "{}"}}
            ],
        ),
        ChatMessage(role="tool", content="ok", tool_call_id="tc1"),
    ],
)
wire = session.to_openai_messages()
assert [m["role"] for m in wire] == ["system", "user", "assistant", "tool"]
assert wire[2]["tool_calls"][0]["function"]["name"] == "f"

loaded_after = [name for name in forbidden if name in sys.modules]
assert not loaded_after, f"Heavy SDKs imported during cold helper checks: {loaded_after}"
"""
    )


def test_lazy_sdk_compatibility_exports_resolve_on_demand() -> None:
    _run_python_in_clean_subprocess(
        """
import sys
from unittest.mock import patch

import httpx

import backend.copilot.graphiti.context_refresh as context_refresh
import backend.copilot.graphiti.fact_attributes as fact_attributes
import backend.copilot.graphiti.falkordb_driver as falkordb_driver
import backend.copilot.graphiti.recall as recall
import backend.copilot.provider_failure as provider_failure
import backend.copilot.provider_failure_wording as provider_failure_wording
import backend.util.llm.providers as providers

assert "openai" not in sys.modules
assert "anthropic" not in sys.modules
assert "graphiti_core" not in sys.modules

# providers.openai / providers.anthropic preserve patch() compatibility.
with patch("backend.util.llm.providers.openai.AsyncOpenAI") as mock_oai:
    assert providers.openai.AsyncOpenAI is mock_oai
with patch("backend.util.llm.providers.anthropic.AsyncAnthropic") as mock_ant:
    assert providers.anthropic.AsyncAnthropic is mock_ant
assert "openai" in sys.modules
assert "anthropic" in sys.modules

# Once openai is loaded, error classifiers recognize real OpenAI exceptions.
import openai

req = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
resp = httpx.Response(401, request=req)
auth_err = openai.AuthenticationError("bad key", response=resp, body=None)
failure = provider_failure.classify(auth_err, auth_provider="codex")
assert failure is not None
assert failure.kind is provider_failure.ProviderFailureKind.AUTH_EXPIRED
assert provider_failure_wording.chatgpt_message(auth_err) is not None

# Graphiti lazy compatibility exports preserve identity and types.
assert context_refresh.REFRESH_RECIPE is context_refresh.REFRESH_RECIPE
assert falkordb_driver.AutoGPTFalkorDriver is falkordb_driver.AutoGPTFalkorDriver
assert fact_attributes.SAVE_CLAUSES is fact_attributes.SAVE_CLAUSES
assert fact_attributes.MERGING_SAVES is fact_attributes.MERGING_SAVES
assert fact_attributes.EdgeMergingSession is fact_attributes.EdgeMergingSession
assert recall._LIVE_SEARCH_FILTER is recall._LIVE_SEARCH_FILTER
assert "graphiti_core" in sys.modules
"""
    )


def test_sentry_init_disables_auto_enabling_integrations_and_attaches_sdk_lazily() -> (
    None
):
    _run_python_in_clean_subprocess(
        """
import os
import sys

# Clean subprocess has no pytest loaded, so sentry_init() actually runs.
os.environ.pop("PYTEST_CURRENT_TEST", None)
os.environ["SENTRY_DSN"] = "https://key@sentry.invalid/1"

import sentry_sdk
from backend.util import clients, metrics

metrics.sentry_init()
client = sentry_sdk.get_client()
assert client.is_active()
assert {"fastapi", "starlette", "httpx", "redis", "aiohttp"} <= set(client.integrations)

for heavy in ("anthropic", "openai", "google.genai", "sqlalchemy", "mcp"):
    assert heavy not in sys.modules, f"sentry_init eagerly imported {heavy}"

# Shared OpenAI client factory attaches the deferred OpenAI integration.
clients._openai_client("sk-test")
assert "openai" in client.integrations
from sentry_sdk.integrations.openai import OpenAIIntegration
oai_inst = client.get_integration(OpenAIIntegration)
assert oai_inst is not None
assert oai_inst.include_prompts is False

# Lazily enabling Anthropic attaches it with prompts disabled.
metrics.enable_sentry_sdk_integration("anthropic")
assert "anthropic" in client.integrations
from sentry_sdk.integrations.anthropic import AnthropicIntegration
inst = client.get_integration(AnthropicIntegration)
assert inst is not None
assert inst.include_prompts is False
"""
    )
