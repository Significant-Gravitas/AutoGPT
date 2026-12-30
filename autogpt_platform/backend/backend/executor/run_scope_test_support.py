"""For the run manager's tests only: the scope the writes made for a run name
(`backend.executor.manager._acting_for_the_run`), and what a database manager
call made now would carry."""

from backend.data.acting_for import ActingFor, acting_for_headers

# The run's scope, as each write made for it names it (`acting_for`).
RUN_SCOPE = ActingFor(
    user_id="user-1", organization_id="org-1", team_id="team-1", access="execute"
)


def named_scope() -> ActingFor | None:
    """The scope a database manager call made now would name, if any."""
    sent = acting_for_headers()
    return ActingFor.model_validate_json(sent["X-Acting-For"]) if sent else None
