"""Who may hand work over to an expert, and how Otto is recorded doing it."""

# Who handed the work over when it was Otto, who has no expert row. Recorded
# as ``handed_off_from_expert_id`` so the receiving chat reads as handed over
# (its questions reach Home, the caller cannot poll it) rather than delegated.
OTTO_HANDOFF_SENDER = "otto"


def handoff_refusal(
    target_id: str,
    prompt: str,
    caller_expert_id: str | None,
    *,
    otto_may_hand_off: bool = False,
) -> str | None:
    """Why this handoff can't even be attempted, or ``None`` if it can."""
    if not target_id:
        return "expert_id is required"
    if not prompt.strip():
        return "prompt is required"
    if caller_expert_id is None and not otto_may_hand_off:
        # The ``handoff`` tool group already hides and refuses this tool for a
        # plain Otto session while tasks are off, so this is defence in depth.
        # With tasks on Otto hands over too, recorded as
        # ``OTTO_HANDOFF_SENDER``: a null ``handed_off_from_expert_id`` beside
        # ``delegated_by_session_id`` would fail the Home pending-question
        # predicate's re-admit arm (``copilot/db.py``) and the receiving
        # expert's question would vanish from Home with nothing logged.
        return (
            "Only an expert can hand a task over. Delegate it with "
            "delegate_to_expert, or tell the user which expert should own it."
        )
    if target_id == caller_expert_id:
        return (
            "You are that expert — the task is already yours. Do it, or "
            "use run_sub_session to isolate it in a fresh context."
        )
    return None
