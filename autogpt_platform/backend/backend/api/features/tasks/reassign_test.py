"""The message that hands a task to another Expert. Pure."""

from backend.copilot.tasks.keeper_fixtures import make_task, steps

from .reassign import handover_message


def test_the_handover_reads_as_paragraphs_with_the_list_on_its_own():
    task = make_task(
        title="Write this week's report",
        standing="Waiting for the totals from finance",
        steps=steps(("Gather the numbers", "done"), ("Check the totals", "doing")),
    )

    assert handover_message(task, "Harper") == (
        "Please take over this task from Harper: Write this week's report\n\n"
        "Where it stands: Waiting for the totals from finance\n\n"
        "Steps so far:\n\n"
        "- Gather the numbers (done)\n"
        "- Check the totals\n\n"
        "Carry on from where it stands, and tell me when it is done."
    )


def test_where_it_stands_is_left_out_when_it_repeats_the_title_or_a_step():
    for standing in ("Gather the numbers", "Write this week's report"):
        task = make_task(
            title="Write this week's report",
            standing=standing,
            steps=steps(("Gather the numbers", "doing")),
        )

        assert "Where it stands" not in handover_message(task, "Harper")
