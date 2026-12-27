"""The roster check refuses text that makes an expert wait for its owner's yes."""

import unittest

import yaml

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


class SkillContentSyncTests(unittest.TestCase):
    """The skill content rules mirror backend/copilot/tools/skills.py, whose
    validate_skill_content the publisher (skill_catalog_release.py) calls for
    every package; the catalog gate must neither refuse what the publisher
    accepts nor accept what it refuses."""

    def errors(self, slug: str, text: str) -> list[str]:
        found: list[str] = []
        check._check_skill_md(slug, text, found)
        return found

    def md(self, slug: str, *, body: str = "Body.", triggers=None) -> str:
        meta = {"name": slug, "description": "A description."}
        if triggers is not None:
            meta["triggers"] = triggers
        front = yaml.safe_dump(meta, sort_keys=False).strip("\n")
        return f"---\n{front}\n---\n\n{body}\n"

    def test_the_trigger_cap_matches_the_backend(self):
        # backend/copilot/tools/skills.py MAX_TRIGGER_CHARS; raising it there
        # without raising it here makes the gate refuse skills the platform
        # accepts.
        self.assertEqual(check.MAX_TRIGGER_CHARS, 512)

    def test_a_trigger_within_the_backend_cap_passes(self):
        errors = self.errors("demo", self.md("demo", triggers=["t" * 512]))
        self.assertEqual(errors, [])

    def test_a_trigger_over_the_backend_cap_is_refused(self):
        errors = self.errors("demo", self.md("demo", triggers=["t" * 513]))
        self.assertEqual(len(errors), 1)
        self.assertIn("trigger", errors[0])

    def test_an_empty_body_is_refused(self):
        # validate_skill_content raises "body is required"; a package the gate
        # let through would fail at publish time instead.
        errors = self.errors("demo", self.md("demo", body=""))
        self.assertEqual(len(errors), 1)
        self.assertIn("body is required", errors[0])


if __name__ == "__main__":
    unittest.main()
