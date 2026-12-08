"""The context re-sent after a compaction never exceeds the CLI's hook cap."""

from backend.copilot.context_blocks import ContextBlock, render_context_blocks

from .after_compaction import (
    AFTER_COMPACTION_MAX_PARTS,
    AFTER_COMPACTION_PART_BUDGET,
    fit_after_compaction,
    shorten_block,
    utf16_len,
)

_LEAD = "The conversation was just compacted; here are the blocks again:\n\n"
# The CLI 2.1.284 threshold: longer than this and the model gets a preview.
_CLI_HOOK_CAP = 10_000


def _block(tag: str, size: int, *, item: str = "x") -> ContextBlock:
    """A ``<tag>`` block of exactly ``size`` characters as the message carries
    it, trailing blank line included, holding one line of ``item`` repeated."""
    frame = f"<{tag}>\n\n</{tag}>\n\n"
    return ContextBlock(tag=tag, head=item * (size - len(frame)))


def _skills_block(n_entries: int) -> ContextBlock:
    return ContextBlock(
        tag="available_skills",
        head="Skills are reusable procedures loaded with `tool:read_skill`.",
        items=tuple(
            f"- name: skill-{i:03d} — Does thing number {i} for the user — "
            f"triggers: thing {i}, chore {i}"
            for i in range(n_entries)
        ),
    )


class TestFitUnderBudget:
    def test_small_context_is_one_unchanged_part(self):
        blocks = [_skills_block(3), _block("user_context", 400)]

        fitted = fit_after_compaction(_LEAD, blocks)

        assert fitted.parts == [_LEAD + render_context_blocks(blocks)]
        assert fitted.dropped == [] and fitted.shortened == []
        assert fitted.delivered_chars == fitted.rebuilt_chars

    def test_nothing_rebuilt_sends_nothing(self):
        assert fit_after_compaction(_LEAD, []).parts == []


class TestFitOverBudget:
    def test_splits_between_blocks_and_keeps_order(self):
        blocks = [
            _block("available_skills", 6_000),
            _block("team_context", 5_000),
            _block("session_context", 4_000),
            _block("user_context", 3_000),
        ]

        fitted = fit_after_compaction(_LEAD, blocks)

        assert len(fitted.parts) == 3
        assert fitted.parts[0] == _LEAD + blocks[0].text
        assert fitted.parts[1] == blocks[1].text + blocks[2].text
        assert fitted.parts[2] == blocks[3].text
        assert all(utf16_len(p) <= AFTER_COMPACTION_PART_BUDGET for p in fitted.parts)
        assert fitted.dropped == [] and fitted.shortened == []

    def test_prod_maximum_fits_in_the_parts_without_cuts(self):
        # The largest first-turn context seen in prod (22,762 characters)
        # in its largest blocks.
        blocks = [
            _block("available_skills", 9_000),
            _block("expert_workflows", 6_042),
            _block("team_context", 7_462),
            _block("session_context", 109),
            _block("user_context", 149),
        ]

        fitted = fit_after_compaction(_LEAD, blocks)

        assert len(fitted.parts) <= AFTER_COMPACTION_MAX_PARTS
        assert "".join(fitted.parts) == _LEAD + render_context_blocks(blocks)

    def test_counts_utf16_units_like_the_cli(self):
        # A non-BMP character is one Python character and two UTF-16 units.
        emoji_block = _block("user_context", 6_000, item="\U0001f600")
        other = _block("session_context", 4_000)

        fitted = fit_after_compaction(_LEAD, [emoji_block, other])

        assert utf16_len(emoji_block.text) > 11_000
        assert all(utf16_len(p) <= _CLI_HOOK_CAP for p in fitted.parts)

    def test_a_lone_surrogate_counts_one_unit_like_the_cli(self):
        # JavaScript counts it as one; encoding it strictly would raise and
        # cost the whole re-send.
        assert utf16_len("a\ud800") == 2

    def test_drops_lowest_priority_blocks_when_parts_run_out(self):
        blocks = {
            "standing_work": _block("standing_work", 9_000),
            "available_skills": _block("available_skills", 9_000),
            "team_context": _block("team_context", 9_000),
            "routines": _block("routines", 9_000),
            "session_context": _block("session_context", 9_000),
            "user_context": _block("user_context", 9_000),
        }

        fitted = fit_after_compaction(_LEAD, list(blocks.values()))

        assert len(fitted.parts) == AFTER_COMPACTION_MAX_PARTS
        assert fitted.dropped == ["standing_work", "team_context"]
        kept = "".join(fitted.parts)
        for tag in ("available_skills", "routines", "session_context", "user_context"):
            assert blocks[tag].text in kept
        # Survivors keep their original order.
        assert kept.index("<available_skills>") < kept.index("<routines>")
        assert kept.index("<routines>") < kept.index("<session_context>")
        assert kept.index("<session_context>") < kept.index("<user_context>")

    def test_unknown_blocks_go_before_known_ones(self):
        blocks = [
            _block("session_context", 9_000),
            _block("future_block", 9_000),
            _block("standing_work", 9_000),
        ]

        fitted = fit_after_compaction(_LEAD, blocks, max_parts=2)

        assert fitted.dropped == ["future_block"]


class TestOversizeBlock:
    def test_skills_index_is_shortened_by_whole_entries(self):
        skills = _skills_block(150)
        assert utf16_len(skills.text) > _CLI_HOOK_CAP
        user = _block("user_context", 500)

        fitted = fit_after_compaction(_LEAD, [skills, user])

        assert fitted.shortened == ["available_skills"]
        assert fitted.dropped == []
        assert all(utf16_len(p) <= AFTER_COMPACTION_PART_BUDGET for p in fitted.parts)
        sent = "".join(fitted.parts)
        assert user.text in sent
        closing = "</available_skills>\n\n"
        sent_skills = sent[
            sent.index("<available_skills>") : sent.index(closing) + len(closing)
        ]
        lines = sent_skills.split("\n")
        assert lines[1].startswith("Skills are reusable procedures")
        entries = [line for line in lines if line.startswith("- name: ")]
        # Every kept entry is whole and in its original order.
        for i, entry in enumerate(entries):
            assert entry.startswith(f"- name: skill-{i:03d} ")
            assert entry.endswith(f"chore {i}")
        assert lines[len(entries) + 2] == (
            f"{150 - len(entries)} more skills are not listed here: call "
            "`tool:list_skills` for the full index."
        )

    def test_block_without_items_is_dropped(self):
        big = _block("user_context", 12_000)
        session = _block("session_context", 200)

        fitted = fit_after_compaction(_LEAD, [big, session])

        assert fitted.dropped == ["user_context"]
        assert fitted.parts == [_LEAD + session.text]

    def test_shorten_keeps_head_and_tail_lines(self):
        block = ContextBlock(
            tag="team_context",
            head="The user has hired these experts:",
            items=tuple(f"- Expert {i} — role (expert id: e{i})" for i in range(50)),
            tail="When a request clearly matches an expert's domain, say so.",
        )

        short = shorten_block(block, 600)

        assert short is not None
        assert utf16_len(short.text) <= 600
        lines = short.text.split("\n")
        assert lines[1] == "The user has hired these experts:"
        assert lines[-4] == "When a request clearly matches an expert's domain, say so."
        assert lines[-5].endswith("call `tool:list_team` for the full roster.")

    def test_a_dropped_last_item_takes_its_other_lines_with_it(self):
        block = ContextBlock(
            tag="available_skills",
            items=tuple(
                f"- name: skill-{i} — Does thing {i}.\nSecond line of {i}."
                for i in range(6)
            ),
        )

        short = shorten_block(block, 230)

        assert short is not None
        assert short.text == (
            "<available_skills>\n"
            "- name: skill-0 — Does thing 0.\nSecond line of 0.\n"
            "- name: skill-1 — Does thing 1.\nSecond line of 1.\n"
            "4 more skills are not listed here: call `tool:list_skills` for "
            "the full index.\n"
            "</available_skills>\n\n"
        )

    def test_an_item_whose_text_looks_like_two_stays_one(self):
        """The items are the ones the builder made, not lines read back out of
        the text: an entry with a line of its own starting ``- `` is still one
        entry, kept or left out whole, and the count of the rest says so."""
        items = tuple(
            f"- name: skill-{i} — Does thing {i}.\n- not an entry of its own"
            for i in range(6)
        )
        block = ContextBlock(tag="available_skills", items=items)

        short = shorten_block(block, 230)

        assert short is not None
        *kept, rest = short.items
        assert tuple(kept) == items[: len(kept)]
        assert rest.startswith(f"{len(items) - len(kept)} more skills ")

    def test_not_shortened_when_the_turn_hides_the_listing_tool(self):
        skills = _skills_block(150)
        session = _block("session_context", 200)

        fitted = fit_after_compaction(
            _LEAD, [skills, session], hidden_tools={"list_skills"}
        )

        assert fitted.dropped == ["available_skills"]
        assert fitted.shortened == []
        assert fitted.parts == [_LEAD + session.text]


def test_a_block_of_exactly_the_budget_goes_out_whole():
    assert AFTER_COMPACTION_PART_BUDGET == 9_500 < _CLI_HOOK_CAP
    block = _block("session_context", 9_500)

    fitted = fit_after_compaction("", [block])

    assert fitted.parts == [block.text]
    assert fitted.dropped == []


def test_a_block_one_over_the_budget_that_cannot_be_shortened_is_dropped():
    fitted = fit_after_compaction("", [_block("session_context", 9_501)])

    assert fitted.parts == []
    assert fitted.dropped == ["session_context"]


class TestLeadOnlyOpensTheFirstPart:
    """Only the first part carries the lead, so a block in any other part has
    the whole budget to itself."""

    _lead = "L" * 300 + "\n\n"

    def test_a_later_block_uses_the_whole_budget(self):
        session = _block("session_context", 400)
        user = _block("user_context", AFTER_COMPACTION_PART_BUDGET - 100)

        fitted = fit_after_compaction(self._lead, [session, user])

        assert fitted.parts == [self._lead + session.text, user.text]
        assert fitted.shortened == fitted.dropped == []

    def test_a_first_block_too_big_to_share_with_the_lead_goes_out_whole(self):
        skills = _skills_block(1)
        big = skills.model_copy(
            update={"head": "s" * (AFTER_COMPACTION_PART_BUDGET - 200)}
        )
        assert (
            utf16_len(self._lead) + utf16_len(big.text) > AFTER_COMPACTION_PART_BUDGET
        )

        fitted = fit_after_compaction(self._lead, [big])

        assert fitted.parts == [self._lead, big.text]
        assert fitted.shortened == fitted.dropped == []
