"""Revocation: make every version that depends on a withdrawn source
unavailable, then restore an independent version or pause the skill."""

from __future__ import annotations

import logging

from backend.copilot.tools.skills import invalidate_skills_index_cache
from backend.data.db_accessors import skill_versions_db
from backend.data.skill_learning import LearningSourceRecord

from .owner_actions import _unavailable_sources, restore_version

logger = logging.getLogger(__name__)


async def invalidate_versions_for_source(
    user_id: str, source: LearningSourceRecord, reason: str
) -> list[str]:
    """Make every version depending on ``source`` (and descendants)
    unavailable; restore a prior eligible version or pause use."""
    versions = skill_versions_db()
    affected = await versions.invalidate_source_versions(user_id, source.id, reason)
    affected_ids = {v.id for v in affected}
    heads_touched = {(v.owner_key, v.skill_name, v.expert_id) for v in affected}
    for owner_key, skill_name, expert_id in heads_touched:
        head = await versions.get_head(user_id, owner_key, skill_name)
        replaced = head.current_version_id if head is not None else None
        if head is None or replaced is None or replaced not in affected_ids:
            continue
        first_fallback = await versions.latest_independent_version_id(user_id, head.id)
        candidate_ids = [first_fallback] if first_fallback is not None else []
        loaded_all = False
        restored = False
        conflict = False
        write_failed = False
        idx = 0
        while idx < len(candidate_ids):
            candidate_id = candidate_ids[idx]
            idx += 1
            candidate = await versions.get_version(user_id, candidate_id)
            if (
                candidate is None
                or candidate.state != "ready"
                or not candidate.content
                or await _unavailable_sources(user_id, expert_id, candidate)
            ):
                if not loaded_all:
                    loaded_all = True
                    more_ids = await versions.list_independent_version_ids(
                        user_id, head.id
                    )
                    candidate_ids.extend(
                        vid for vid in more_ids if vid != first_fallback
                    )
                continue
            outcome = await restore_version(
                user_id=user_id,
                expert_id=expert_id,
                skill_name=skill_name,
                version_id=candidate_id,
                actor_user_id=user_id,
                reason="Restored after a source became unavailable",
                suppress_behavior=False,
                replacing_version_id=replaced,
            )
            if outcome.status == "applied":
                restored = True
                break
            if outcome.status == "conflict":
                conflict = True
                break
            if outcome.status == "write_failed":
                write_failed = True
                break
            if outcome.status in {"stale_eligibility", "blocked_content"}:
                if not loaded_all:
                    loaded_all = True
                    more_ids = await versions.list_independent_version_ids(
                        user_id, head.id
                    )
                    candidate_ids.extend(
                        vid for vid in more_ids if vid != first_fallback
                    )
                continue
            break

        if not restored and not conflict and not write_failed:
            # Conditional: a deletion (or a newer version) landing since the
            # head was read must not inherit this pause.
            await versions.pause_use_if_current(user_id, head.id, replaced)
        await invalidate_skills_index_cache(user_id, expert_id)
    return [v.id for v in affected]
