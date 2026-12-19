from collections.abc import AsyncIterator, Callable

import prisma.models
import pytest
import pytest_asyncio

from backend.util.test import SpinTestServer

from .harness import World, hosted


@pytest_asyncio.fixture(loop_scope="session")
async def world(
    server: SpinTestServer,
    set_platform_payment: Callable[[bool], None],
    monkeypatch: pytest.MonkeyPatch,
) -> AsyncIterator[World]:
    """A scenario's world: the real app, set up as the hosted platform runs it."""
    hosted(monkeypatch)
    set_platform_payment(True)
    async with World.opened(set_platform_payment, monkeypatch, _new_template) as world:
        yield world


async def _new_template(name: str) -> str:
    """A roster template of the sweep's own, for an expert to be hired from."""
    template = await prisma.models.Expert.prisma().create(
        data={
            "name": name,
            "role": "Operations",
            "identity": "You are Frankie, an expert.",
            "isTemplate": True,
        }
    )
    return template.id
