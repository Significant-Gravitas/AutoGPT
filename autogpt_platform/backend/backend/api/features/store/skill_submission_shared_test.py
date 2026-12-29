"""Marketplace submission refuses a skill that uses shared files."""

from unittest.mock import AsyncMock

import pytest

from backend.copilot.tools.skills import (
    ParsedSkill,
    SkillPackage,
    render_skill_markdown,
)
from backend.util.exceptions import PreconditionFailed

from . import skill_submission_db


@pytest.mark.parametrize(
    "body, extra",
    [
        ("Follow _shared/style.md", {"shared": ["style.md"]}),
        ("Follow ../_shared/style.md", {}),
        ("Run the scripts in ../_shared/", {}),
    ],
)
@pytest.mark.asyncio
async def test_a_skill_that_uses_shared_files_cannot_be_published(mocker, body, extra):
    skill = ParsedSkill(name="alpha", description="d", body=body, extra=extra)
    mocker.patch.object(
        skill_submission_db,
        "read_user_skill_package",
        AsyncMock(
            return_value=SkillPackage(skill_md=render_skill_markdown(skill), files=[])
        ),
    )

    with pytest.raises(PreconditionFailed, match="shared files"):
        await skill_submission_db._read_library_package("user-1", "alpha")
