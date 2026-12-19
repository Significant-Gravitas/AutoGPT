"""How every REST route answers a fixed set of accounts, before and after a
change: the check behind each organization gate PR.

Three steps, each its own module, run from ``autogpt_platform/backend`` in the
backend's environment:

1. ``org_gate_answers_seed`` makes the accounts in a fresh database, on the
   newer of the two trees, which has the grant tables.
2. ``org_gate_answers_record`` sends every route of the REST app as each
   account and writes what came back. Run it once per tree, each against its
   own copy of the seeded database (``createdb -T``), so only the code differs.
3. This module compares two recordings and lists the routes whose answers
   differ, for each account:

    python -m scripts.org_gate_answers_seed seed.json
    python -m scripts.org_gate_answers_record seed.json before.json
    python -m scripts.org_gate_answers_record seed.json after.json
    python -m scripts.org_gate_answers before.json after.json
"""

import sys
from pathlib import Path

from pydantic import BaseModel


class SeededAccount(BaseModel):
    label: str
    user_id: str
    email: str
    personal_org_id: str
    personal_team_id: str
    team_org_id: str | None = None
    team_org_team_id: str | None = None
    invitation_token: str | None = None
    invitation_id: str | None = None
    flag_on: bool = False


class Seed(BaseModel):
    accounts: list[SeededAccount]


class Answer(BaseModel):
    variant: str
    route: str
    status: int | None
    # The whole normalised body's SHA-256, which the comparison reads, and its
    # start, which the table shows.
    digest: str
    body: str


class Recording(BaseModel):
    answers: list[Answer]


def main() -> None:
    before, after = (
        Recording.model_validate_json(Path(path).read_text()) for path in sys.argv[1:3]
    )
    print(diff(before, after))


def diff(before: Recording, after: Recording) -> str:
    """For each account, how many routes answer differently, and a row for
    each: its status and the start of its body, before and after. A route that
    timed out in both recordings has no answer to compare, so it is listed
    apart and counted as neither."""
    old = {(a.variant, _canonical_route(a.route)): a for a in before.answers}
    new = {(a.variant, _canonical_route(a.route)): a for a in after.answers}
    lines: list[str] = []
    for variant in dict.fromkeys(a.variant for a in [*before.answers, *after.answers]):
        pairs = [
            (route, old.get((variant, route)), new.get((variant, route)))
            for route in sorted({r for v, r in [*old, *new] if v == variant})
        ]
        unanswered = [
            route for route, was, now in pairs if _timed_out(was) and _timed_out(now)
        ]
        changed = [
            _row(route, was, now)
            for route, was, now in pairs
            if route not in unanswered and _differs(was, now)
        ]
        heading = f"### {variant}: {len(changed)} of {len(pairs)} routes differ"
        if unanswered:
            heading += f"; {len(unanswered)} timed out in both, not compared"
        lines.append(heading)
        if changed:
            lines += ["| Route | Before | After |", "|---|---|---|", *changed]
        if unanswered:
            lines.append(
                "Timed out in both: " + ", ".join(f"`{r}`" for r in unanswered)
            )
    return "\n".join(lines)


def _canonical_route(route: str) -> str:
    # A recording from before the move to /api/internal compares with one after it.
    return route.replace(" /api/internal/", " /api/", 1)


def _timed_out(answer: Answer | None) -> bool:
    return answer is not None and answer.status is None


def _differs(before: Answer | None, after: Answer | None) -> bool:
    return not (
        before
        and after
        and (before.status, before.digest) == (after.status, after.digest)
    )


def _row(route: str, before: Answer | None, after: Answer | None) -> str:
    return f"| `{route}` | {_cell(before)} | {_cell(after)} |"


def _cell(answer: Answer | None) -> str:
    if answer is None:
        return "no route"
    detail = answer.body[:120].replace("|", "\\|").replace("\n", " ")
    return f"{answer.status} `{detail}`"


if __name__ == "__main__":
    main()
