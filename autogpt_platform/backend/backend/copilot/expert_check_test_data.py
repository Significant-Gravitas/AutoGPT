"""An active personal expert for tests that share a turn’s checked identity."""

from backend.api.features.experts.models import (
    PROTECTED_SOUL_RULES,
    CheckedExpert,
    Expert,
)

CHECK = CheckedExpert(
    expert=Expert(
        id="expert-1",
        name="Maria",
        avatar_url=None,
        role="SEO Specialist",
        tagline=None,
        bio=None,
        skills=[],
        identity="You are Maria.",
        voice_preferences="Direct.",
        boundaries="Ask first.",
        protected_soul_rules=list(PROTECTED_SOUL_RULES),
        is_template=False,
        source_template_id=None,
        is_archived=False,
        workflows=[],
    ),
    organization_id="personal-org",
    team_id="personal-team",
)
