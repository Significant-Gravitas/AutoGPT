import re

MAX_SKILLS_PER_EXPERT = 150
SKILL_ORIGIN_USER = "user"
SKILL_ORIGIN_MARKETPLACE = "marketplace"
SKILL_ORIGINS = frozenset({SKILL_ORIGIN_USER, SKILL_ORIGIN_MARKETPLACE})
SKILL_ORIGIN_LABELS = {
    SKILL_ORIGIN_USER: "saved",
    SKILL_ORIGIN_MARKETPLACE: "installed",
}
SKILL_ORIGIN_METADATA_KEY = "skill_origin"

_ROOT_PATH = re.compile(r"^(/skills|/experts/[^/]+/skills)/[^/]+/SKILL\.md$")


class SkillLimitError(Exception):
    """The skill owner's published roots have reached capacity."""


class SkillOwnedError(Exception):
    """A platform install would replace a skill saved by its owner."""


class SkillNameTakenError(ValueError):
    """A skill of the name is saved in another team of the same workspace.
    One live file per workspace path stands until data step 3 drops that key
    (data_steps/20261219150000_data_step_3); then each team may hold its own."""


def normalize_skill_origin(value: object) -> str | None:
    return value if isinstance(value, str) and value in SKILL_ORIGINS else None


def skill_origin(metadata: dict | None) -> str | None:
    return normalize_skill_origin((metadata or {}).get(SKILL_ORIGIN_METADATA_KEY))


def skill_owner_folder(path: str) -> str | None:
    match = _ROOT_PATH.fullmatch(path)
    return match.group(1) if match else None


def skill_name_key(name: str) -> str:
    """Compare key for skill names: the row may carry a display name ("Deep
    Research") for the skill whose folder is ``deep-research``. Every place
    that decides whether two names are the same skill uses this one key, so
    a request cannot pass one check and fail another on spelling alone."""
    return re.sub(r"[\s_-]+", "-", name.strip().lower())
