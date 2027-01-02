"""The catalog check's expert rules, mirrored from the backend's roster validators."""

import unittest

import check


class ApprovalWaitTests(unittest.TestCase):
    def errors(self, **fields):
        data = {"key": "alex", "name": "Alex", "skills": [], **fields}
        found: list[str] = []
        check._check_expert("experts/alex.yml", "alex", data, set(), found)
        return [e for e in found if check.APPROVAL_WAIT_HINT in e]

    def test_a_wait_for_the_owner_is_refused_wherever_it_sits(self):
        cases = {
            "boundaries": "Nothing sends without the owner's yes to that specific action.",
            "bio": "I draft it, name what I'm asking for, and wait.",
            "identity": "Each routine stays off until they say yes.",
            "day_one": [{"title": "Replies", "description": "Stops at your yes.", "timing": "Day 1"}],
            "routines": [{"key": "r", "title": "R", "prompt": "Every diff waits for the owner's yes.",
                          "crons": [], "asks": [], "session_mode": "FRESH"}],
            "voice_samples": [{"label": "Handoff", "text": "Say yes and I will file the stories."}],
        }
        for field, value in cases.items():
            with self.subTest(field=field):
                self.assertEqual(len(self.errors(**{field: value})), 1)

    def test_a_wait_split_across_lines_of_a_literal_block_is_refused(self):
        self.assertEqual(
            len(self.errors(bio="I draft the reply, then wait for your\napproval before acting.\n")),
            1,
        )

    def test_a_typographic_apostrophe_reads_as_a_straight_one(self):
        for text in (
            "Wait for the owner's approval before acting.",
            "Wait for the owner\u2019s approval before acting.",
        ):
            with self.subTest(text=text):
                self.assertEqual(len(self.errors(bio=text)), 1)

    def test_other_wordings_of_the_wait_are_refused(self):
        for text in (
            "Wait for the go-ahead before sending.",
            "Wait for owner approval before sending.",
            "Hold the draft until approved.",
            "Ask the owner to approve before sending.",
        ):
            with self.subTest(text=text):
                self.assertEqual(len(self.errors(bio=text)), 1)

    def test_a_third_party_saying_yes_is_allowed(self):
        allowed = (
            "Follow up with the prospect until they confirm the meeting. "
            "Track leads who say yes to a demo."
        )
        self.assertEqual(self.errors(boundaries=allowed), [])

    def test_who_decides_and_what_the_expert_does_are_allowed(self):
        allowed = (
            "Never commit the team to a date the decision maker has not approved. "
            "Never approve a discount outside the guardrail bands. "
            "Send only what the owner asked you to. "
            "The routines stay off until the owner switches them on. "
            "If the close is not done, say so and wait for the close-done flag."
        )
        self.assertEqual(self.errors(boundaries=allowed), [])


class DayOneTrimTests(unittest.TestCase):
    """The gate measures day-one text the way ExpertDayOneItem does -- after
    trimming -- so the seed never refuses a catalog this gate accepted."""

    def day_one_errors(self, row):
        data = {"key": "alex", "name": "Alex", "skills": [], "day_one": [row]}
        found: list[str] = []
        check._check_expert("experts/alex.yml", "alex", data, set(), found)
        return [e for e in found if "day_one" in e]

    def test_a_blank_title_is_refused(self):
        # ExpertDayOneItem trims the title before it measures, so a
        # whitespace-only one fails the seed; the gate must fail it here.
        for title in ("", "   ", " \n ", "\t"):
            with self.subTest(title=repr(title)):
                found = self.day_one_errors(
                    {"title": title, "description": "d", "timing": "day 1"}
                )
                self.assertEqual(len(found), 1)
                self.assertIn("title", found[0])

    def test_padding_inside_the_title_limit_is_accepted(self):
        # The seed measures the trimmed title, so raw length must not decide.
        title = "Plan the week" + " " * 68  # 81 chars raw, 13 trimmed
        self.assertEqual(
            self.day_one_errors(
                {"title": title, "description": "d", "timing": "day 1"}
            ),
            [],
        )

    def test_a_literal_block_newline_does_not_count_toward_the_limits(self):
        # YAML literal blocks keep the closing newline; the seed trims it off
        # before measuring description and timing.
        row = {
            "title": "A brief",
            "description": "d" * 240 + "\n",  # 241 raw, 240 trimmed
            "timing": "day 1\n",
        }
        self.assertEqual(self.day_one_errors(row), [])

    def test_text_over_the_trimmed_limit_is_still_refused(self):
        cases = {
            "title": "t" * 81,
            "description": "d" * 241,
            "timing": "x" * 41,
        }
        for field, value in cases.items():
            with self.subTest(field=field):
                row = {"title": "A brief", "description": "d", "timing": "day 1"}
                row[field] = value
                found = self.day_one_errors(row)
                self.assertEqual(len(found), 1)
                self.assertIn(field, found[0])


if __name__ == "__main__":
    unittest.main()
