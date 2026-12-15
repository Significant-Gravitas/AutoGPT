"""Build-time generator for ``backend/blocks/_manifest.json``.

Scans and validates every concrete block class under ``backend.blocks`` once at
image build time and writes a compact JSON manifest mapping each block UUID to
its defining module, class name, block type, example flag, and credential
provider requirements — plus the sorted list of lightweight modules that
register SDK providers in ``AutoRegistry``.

At runtime, ``backend.blocks.load_all_blocks()`` reads this manifest to return
a ``LazyBlockRegistry`` that loads only the SDK provider config modules up
front and imports individual block modules on demand.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any
from unittest.mock import patch

from backend.blocks import (
    MANIFEST_PATH,
    MANIFEST_VERSION,
    _discover_all_blocks,
    compute_blocks_source_fingerprint,
)
from backend.sdk.registry import AutoRegistry

_PROVIDER_MARKERS = (
    "ProviderBuilder",
    "AutoRegistry.register_provider",
    "AutoRegistry.register_api_key",
)


def _caller_block_module() -> str | None:
    frame = sys._getframe(2)
    while frame is not None:
        mod_name = frame.f_globals.get("__name__", "")
        if isinstance(mod_name, str) and mod_name.startswith("backend.blocks."):
            return mod_name
        frame = frame.f_back
    return None


def _static_provider_modules(blocks_root: Path) -> set[str]:
    """Find every non-test block module that declares an SDK provider.

    Complements runtime tracking so ``build_manifest()`` stays deterministic
    even if some provider modules were already imported in the same process.
    """
    found: set[str] = set()
    for path in sorted(blocks_root.rglob("*.py")):
        if (
            not path.is_file()
            or path.name in {"__init__.py", "conftest.py"}
            or path.name.startswith("test_")
            or path.name.endswith("_test.py")
        ):
            continue
        rel = path.relative_to(blocks_root)
        if {"test", "tests"}.intersection(rel.parts[:-1]):
            continue
        source = path.read_text(encoding="utf-8")
        if any(marker in source for marker in _PROVIDER_MARKERS):
            mod_rel = str(rel)[:-3].replace(os.path.sep, ".")
            found.add(f"backend.blocks.{mod_rel}")
    return found


def build_manifest() -> dict[str, Any]:
    """Discover all blocks and provider modules and return the manifest dict."""
    blocks_root = MANIFEST_PATH.parent
    provider_modules = _static_provider_modules(blocks_root)

    orig_register_provider = AutoRegistry.register_provider
    orig_register_api_key = AutoRegistry.register_api_key

    def tracked_register_provider(provider: Any) -> None:
        if (mod := _caller_block_module()) is not None:
            provider_modules.add(mod)
        orig_register_provider(provider)

    def tracked_register_api_key(provider: str, env_var_name: str) -> None:
        if (mod := _caller_block_module()) is not None:
            provider_modules.add(mod)
        orig_register_api_key(provider, env_var_name)

    with (
        patch.object(AutoRegistry, "register_provider", tracked_register_provider),
        patch.object(AutoRegistry, "register_api_key", tracked_register_api_key),
    ):
        all_blocks = _discover_all_blocks(load_examples=True)

    if not all_blocks:
        raise RuntimeError("No blocks discovered when building block manifest")

    blocks_payload: dict[str, dict[str, Any]] = {}
    for block_id, block_cls in sorted(all_blocks.items()):
        block = block_cls()
        mod_name = block_cls.__module__
        is_example = mod_name == "backend.blocks.examples" or mod_name.startswith(
            "backend.blocks.examples."
        )
        credential_inputs = block.input_schema.get_credentials_fields_info()
        cred_specs = [
            {
                "field": field_name,
                "providers": [p.value for p in (field_info.provider or ())],
                "supported_types": list(field_info.supported_types),
            }
            for field_name, field_info in credential_inputs.items()
        ]
        blocks_payload[block_id] = {
            "module": mod_name,
            "class_name": block_cls.__name__,
            "block_type": block.block_type.value,
            "is_example": is_example,
            "credential_providers": cred_specs,
        }

    return {
        "version": MANIFEST_VERSION,
        "sources_fingerprint": compute_blocks_source_fingerprint(blocks_root),
        "provider_modules": sorted(provider_modules),
        "blocks": blocks_payload,
    }


def write_manifest(target: Path = MANIFEST_PATH) -> dict[str, Any]:
    """Generate and atomically write the block manifest to ``target``."""
    manifest = build_manifest()
    payload = json.dumps(manifest, sort_keys=True, separators=(",", ":")) + "\n"
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=".block-manifest-", suffix=".tmp", dir=str(target.parent)
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(payload)
        os.chmod(tmp_name, 0o644)
        os.replace(tmp_name, target)
    except BaseException:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return manifest


def main() -> None:
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else MANIFEST_PATH
    manifest = write_manifest(target)
    print(
        f"Generated block manifest: {len(manifest['blocks'])} blocks, "
        f"{len(manifest['provider_modules'])} provider modules -> {target}"
    )


if __name__ == "__main__":
    main()
