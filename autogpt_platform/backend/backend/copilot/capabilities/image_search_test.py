"""Image requests land on the AI Image Generator, which runs on credits.

The platform no longer supplies an Ideogram key, so the Ideogram block runs
only on a key the user connects. Without one it is an unconnected service and
must not lead an image search; a search naming Ideogram still finds it.
"""

import pytest

from backend.copilot.tools import TOOL_GROUPS, TOOL_REGISTRY
from backend.integrations.credentials_store import SYSTEM_PROVIDERS

from .index import CapabilityIndex
from .ranking import ConnectionState
from .registry import build_entries

GENERATOR = "AIImageGeneratorBlock"
IDEOGRAM = "IdeogramModelBlock"
IMAGE_QUERIES = [
    "generate an image",
    "image generation",
    "AI image generator",
    "make an image from a prompt",
    "generate an image with text in it",
]


@pytest.fixture(scope="module")
def index() -> CapabilityIndex:
    return CapabilityIndex(build_entries(TOOL_REGISTRY, TOOL_GROUPS))


@pytest.fixture
def platform_keys_only() -> ConnectionState:
    assert "ideogram" not in SYSTEM_PROVIDERS
    assert "replicate" in SYSTEM_PROVIDERS
    return ConnectionState(providers=frozenset(SYSTEM_PROVIDERS))


@pytest.mark.parametrize("context", ["direct", "graph"])
@pytest.mark.parametrize("query", IMAGE_QUERIES)
def test_an_image_request_leads_with_the_ai_image_generator(
    index, platform_keys_only, query, context
):
    names = index.search(query, connections=platform_keys_only, context=context).names
    assert GENERATOR in names, f"{query!r} -> {names}"
    if IDEOGRAM in names:
        assert names.index(GENERATOR) < names.index(IDEOGRAM), f"{query!r} -> {names}"


def test_a_search_naming_ideogram_still_finds_its_block(index, platform_keys_only):
    names = index.search("ideogram", connections=platform_keys_only).names
    assert names[0] == IDEOGRAM
