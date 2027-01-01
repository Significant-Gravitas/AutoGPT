from unittest.mock import patch

from backend.data.execution import ExecutionContext
from backend.integrations.credential_scope import TeamExpertActor, acting_as
from backend.util.sandbox_metadata import SandboxMetadata, deployment_env, owned_by_user

_USER = "user-1111"
_SESSION = "sess-2222"
_EXPERT = "expert-3333"
_GRAPH = "graph-4444"
_GRAPH_EXEC = "gexec-5555"
_NODE_EXEC = "nexec-6666"
_BLOCK = "block-7777"


def _context(**overrides) -> ExecutionContext:
    fields = dict(
        user_id=_USER,
        session_id=_SESSION,
        expert_id=_EXPERT,
        graph_id=_GRAPH,
        graph_exec_id=_GRAPH_EXEC,
        node_exec_id=_NODE_EXEC,
    )
    fields.update(overrides)
    return ExecutionContext(**fields)


class TestAsE2B:
    def test_prefixes_keys_and_drops_unset_fields(self):
        meta = SandboxMetadata(
            owner="session:s", kind="shell", source="copilot", env="x"
        )
        assert meta.as_e2b() == {
            "service": "autogpt-platform",
            "autogpt_owner": "session:s",
            "autogpt_kind": "shell",
            "autogpt_source": "copilot",
            "autogpt_env": "x",
        }

    def test_values_are_all_strings(self):
        meta = SandboxMetadata.for_block(_context(), "code", _BLOCK, "tpl")
        assert all(isinstance(v, str) for v in meta.as_e2b().values())


class TestParse:
    def test_round_trips_our_own_metadata(self):
        meta = SandboxMetadata.for_block(_context(), "code", _BLOCK, "tpl-1")
        assert SandboxMetadata.parse(meta.as_e2b()) == meta

    def test_another_services_metadata_is_not_ours(self):
        reviewer = {"purpose": "review", "repo": "org/repo", "job_id": "j1"}
        assert SandboxMetadata.parse(reviewer) is None
        assert SandboxMetadata.parse({**reviewer, "service": "pr-reviewer"}) is None

    def test_untagged_legacy_box_is_not_ours(self):
        assert SandboxMetadata.parse({"autogpt_owner": "session:s"}) is None

    def test_unknown_and_missing_keys(self):
        stamped = {
            "service": "autogpt-platform",
            "autogpt_owner": "session:s",
            "autogpt_kind": "shell",
            "autogpt_source": "copilot",
            "autogpt_env": "dev",
            "autogpt_future_key": "ignored",
        }
        parsed = SandboxMetadata.parse(stamped)
        assert parsed is not None and parsed.owner == "session:s"
        del stamped["autogpt_kind"]
        assert SandboxMetadata.parse(stamped) is None


class TestForCopilot:
    def test_stamps_env_from_settings(self):
        with patch("backend.util.sandbox_metadata.deployment_env", return_value="prod"):
            meta = SandboxMetadata.for_copilot("session:s", "shell")
        assert meta.as_e2b()["autogpt_env"] == "prod"

    def test_carries_provenance(self):
        meta = SandboxMetadata.for_copilot(
            f"expert:{_EXPERT}",
            "desktop",
            user_id=_USER,
            session_id=_SESSION,
            expert_id=_EXPERT,
            template="desktop",
            mounts="attached",
        )
        assert meta.as_e2b() == {
            "service": "autogpt-platform",
            "autogpt_owner": f"expert:{_EXPERT}",
            "autogpt_kind": "desktop",
            "autogpt_source": "copilot",
            "autogpt_env": deployment_env(),
            "autogpt_user": _USER,
            "autogpt_session": _SESSION,
            "autogpt_expert": _EXPERT,
            "autogpt_template": "desktop",
            "autogpt_mounts": "attached",
        }


class TestForBlock:
    def test_traces_to_the_node_execution(self):
        meta = SandboxMetadata.for_block(_context(), "code", _BLOCK, "tpl-1")
        assert meta.as_e2b() == {
            "service": "autogpt-platform",
            "autogpt_owner": f"graph_exec:{_GRAPH_EXEC}",
            "autogpt_kind": "code",
            "autogpt_source": "block",
            "autogpt_env": deployment_env(),
            "autogpt_user": _USER,
            "autogpt_session": _SESSION,
            "autogpt_expert": _EXPERT,
            "autogpt_graph": _GRAPH,
            "autogpt_graph_exec": _GRAPH_EXEC,
            "autogpt_node_exec": _NODE_EXEC,
            "autogpt_block": _BLOCK,
            "autogpt_template": "tpl-1",
        }

    def test_owner_falls_back_to_user_then_block(self):
        by_user = SandboxMetadata.for_block(
            _context(graph_exec_id=None), "desktop", _BLOCK
        )
        assert by_user.owner == f"user:{_USER}"
        by_block = SandboxMetadata.for_block(
            _context(graph_exec_id=None, user_id=None), "desktop", _BLOCK
        )
        assert by_block.owner == f"block:{_BLOCK}"

    def test_empty_template_is_omitted(self):
        meta = SandboxMetadata.for_block(_context(), "code", _BLOCK, "")
        assert "autogpt_template" not in meta.as_e2b()

    def test_without_context_still_identifies_the_block(self):
        meta = SandboxMetadata.for_block(None, "claude_code", _BLOCK, "base")
        assert meta.as_e2b() == {
            "service": "autogpt-platform",
            "autogpt_owner": f"block:{_BLOCK}",
            "autogpt_kind": "claude_code",
            "autogpt_source": "block",
            "autogpt_env": deployment_env(),
            "autogpt_block": _BLOCK,
            "autogpt_template": "base",
        }


class TestOwnedByUser:
    """A caller-supplied sandbox id is only usable if the box was stamped
    for that user; anything else, including an unstamped box, is refused."""

    def test_the_stamped_user_owns_it(self):
        stamped = SandboxMetadata.for_block(_context(), "code", _BLOCK).as_e2b()
        assert owned_by_user(stamped, _USER)

    def test_another_user_does_not(self):
        stamped = SandboxMetadata.for_block(_context(), "code", _BLOCK).as_e2b()
        assert not owned_by_user(stamped, "user-9999")

    def test_a_teams_expert_goes_back_to_its_own_boxes_only(self):
        """Never to one of the user's own, made without it."""
        theirs = SandboxMetadata.for_block(_context(), "code", _BLOCK).as_e2b()
        with acting_as(
            TeamExpertActor(
                expert_id="ada", organization_id="org", team_id="team", user_id=_USER
            )
        ):
            made_for_it = SandboxMetadata.for_block(
                _context().model_copy(update={"expert_id": "ada"}), "code", _BLOCK
            ).as_e2b()
        assert owned_by_user(made_for_it, _USER, teams_expert="ada")
        assert not owned_by_user(made_for_it, _USER, teams_expert="another")
        assert not owned_by_user(theirs, _USER, teams_expert="ada")
        # Nor does the user go back to one of its.
        assert not owned_by_user(made_for_it, _USER)
        by_their_own = SandboxMetadata.for_block(
            _context().model_copy(update={"expert_id": "private"}), "code", _BLOCK
        ).as_e2b()
        assert owned_by_user(by_their_own, _USER)
        assert not owned_by_user(made_for_it, "user-9999", teams_expert="ada")

    def test_a_box_stamped_without_a_user_belongs_to_nobody(self):
        stamped = SandboxMetadata.for_block(None, "code", _BLOCK).as_e2b()
        assert not owned_by_user(stamped, _USER)
        assert not owned_by_user(stamped, None)

    def test_an_unstamped_or_foreign_box_is_refused(self):
        assert not owned_by_user({}, _USER)
        assert not owned_by_user(
            {"service": "pr-reviewer", "autogpt_user": _USER}, _USER
        )

    def test_asked_for_a_kind_only_a_box_of_that_kind_is_owned(self):
        code = SandboxMetadata.for_block(_context(), "code", _BLOCK).as_e2b()
        claude = SandboxMetadata.for_block(_context(), "claude_code", _BLOCK).as_e2b()
        assert owned_by_user(code, _USER, kind="code")
        assert not owned_by_user(claude, _USER, kind="code")
        # Without a kind, the user alone decides, as before.
        assert owned_by_user(claude, _USER)
