"""Tests for prompting helpers."""

import importlib

import pytest

from backend.blocks.desktop._api import DISPLAY
from backend.copilot import prompting
from backend.copilot.service import CACHEABLE_SYSTEM_PROMPT
from backend.copilot.tools.e2b_sandbox import SandboxOwner


class TestGetSdkSupplementStaticPlaceholder:
    """get_sdk_supplement must return a static string so the system prompt is
    identical for all users and sessions, enabling cross-user prompt-cache hits.
    """

    def setup_method(self):
        # Reset the module-level singleton before each test so tests are isolated.
        importlib.reload(prompting)

    def test_local_mode_uses_placeholder_not_uuid(self):
        result = prompting.get_sdk_supplement(use_e2b=False)
        assert "/tmp/copilot-<session-id>" in result

    def test_local_mode_is_idempotent(self):
        first = prompting.get_sdk_supplement(use_e2b=False)
        second = prompting.get_sdk_supplement(use_e2b=False)
        assert first == second, "Supplement must be identical across calls"

    def test_e2b_mode_uses_home_user(self):
        result = prompting.get_sdk_supplement(use_e2b=True)
        assert "/home/user" in result

    def test_e2b_mode_has_no_session_placeholder(self):
        result = prompting.get_sdk_supplement(use_e2b=True)
        assert "<session-id>" not in result

    def test_local_pc_mode_describes_the_real_machine_boundary(self):
        result = prompting.get_local_pc_sdk_supplement()
        assert "real local machine" in result
        assert "not in a cloud or" in result
        assert "shell is\n  not limited by that file jail" in result
        assert "<local-pc-allowed-root>" in result
        assert "Full Linux environment" not in result
        assert "pre-authenticated" not in result
        assert "`read_tool_result`" in result

    @pytest.mark.parametrize("use_e2b", [False, True])
    def test_sdk_results_use_the_mcp_read_handler(self, use_e2b):
        result = prompting.get_sdk_supplement(use_e2b=use_e2b)
        sections = [
            next(line for line in result.splitlines() if "tool-results/" in line)
        ]
        if use_e2b:
            sections.append(
                result.split("### SDK tool-result files in E2B\n", 1)[1].split(
                    "\n### ", 1
                )[0]
            )
        for guidance in sections:
            assert "`read_tool_result`" in guidance
            assert "`Read`" not in guidance


class TestComputerNote:
    """A plain chat on E2B is told it has a screen; an expert session is told
    by its own ``<expert_computer>`` block instead, and a local session has no
    computer at all."""

    def test_plain_e2b_session_learns_about_the_screen(self):
        result = prompting.get_sdk_supplement(use_e2b=True)
        assert result.count("### Your computer") == 1
        assert "`start_desktop`" in result
        assert "`desktop_browser`" in result
        assert "lost when the sandbox is replaced" in result
        assert "sign into personal accounts" in result

    def test_screen_shows_only_what_runs_in_the_sandbox(self):
        """``browser_*`` drives a browser outside the sandbox, so the model
        must not offer the user a takeover of something the screen never
        shows."""
        result = prompting.get_sdk_supplement(use_e2b=True)
        assert f"DISPLAY={DISPLAY}" in result
        assert "`browser_*` tools run elsewhere" in result

    def test_no_computer_note_without_e2b(self):
        result = prompting.get_sdk_supplement(use_e2b=False)
        assert "### Your computer" not in result
        assert "start_desktop" not in result
        assert (
            prompting.get_sdk_supplement(use_e2b=False, expert_session=True) == result
        )

    def test_expert_session_differs_only_by_the_computer_note(self):
        plain = prompting.get_sdk_supplement(use_e2b=True)
        expert = prompting.get_sdk_supplement(use_e2b=True, expert_session=True)
        assert "### Your computer" not in expert
        assert plain.replace(prompting._COMPUTER_NOTE, "") == expert

    def test_note_sits_inside_the_tool_notes_before_the_follow_up_rules(self):
        result = prompting.get_sdk_supplement(use_e2b=True)
        assert (
            result.index("## Tool notes")
            < result.index("### Your computer")
            < result.index("# `<user_follow_up>` blocks")
        )


class TestUploadedFilesAreInWorkspaceStorage:
    """Two stores are called "workspace": workspace storage (uploads, the Files
    page, ``write_workspace_file``) and the sandbox folder ``~/workspace``.
    An agent that looked only in the folder told users their files were gone
    (SECRT-3188)."""

    def test_both_engines_send_the_model_to_a_workspace_wide_listing(self):
        # Baseline appends SHARED_TOOL_NOTES directly; SDK through the supplement.
        notes = prompting.SHARED_TOOL_NOTES
        assert "not even `~/workspace`" in notes
        assert "`list_workspace_files(include_all_sessions=true)`" in notes
        assert "Never call a file missing until that listing lacks it." in notes

    def test_the_computer_note_says_uploads_are_not_in_the_folder(self):
        result = prompting.get_sdk_supplement(use_e2b=True)
        assert "`~/workspace` is a folder on this machine, not workspace storage" in (
            result
        )


class TestCredentialsSurfacingGuardrails:
    """The eager-card and never-claim-a-card rules live in the base system
    prompt (service.py). The supplement keeps the mechanics: stop on the card,
    connect-only calls, credentials-only cards, rejections and pickers.
    """

    @pytest.mark.parametrize("use_e2b", [False, True])
    def test_prompt_stops_on_the_sign_in_card(self, use_e2b):
        result = prompting.get_sdk_supplement(use_e2b=use_e2b)
        assert (
            "returns a sign-in card (`setup_requirements`). Show it and stop." in result
        )

    def test_pickers_are_called_with_null_not_asked_for(self):
        result = prompting.get_sdk_supplement(use_e2b=False)
        assert "with the field set to `null`" in result
        assert "Don't ask for the id or URL" in result

    def test_prompt_distinguishes_an_expert_grant_from_a_sign_in(self):
        """An expert session's ``find_capability`` reports an account-owned
        credential the expert lacks as ``needs_expert_grant``; the model must
        ask for a grant, not send the user back through sign-in."""
        result = prompting.get_sdk_supplement(use_e2b=False)
        step = result[result.index('`connected: "needs_expert_grant"`') :]
        step = " ".join(step[: step.index("4. `review_required`")].split())
        assert "Don't ask the user to sign in" in step
        assert "Grant button" in step
        assert "Ask the user to grant access" in step

    def test_prompt_contains_rejection_rule(self):
        """This section collects rules from several PRs at once, so a merge
        that takes one side drops a rule silently."""
        result = prompting.get_sdk_supplement(use_e2b=False)
        assert "refused a credential the user already has" in result
        assert "To only connect an account" in result
        assert 'input={"connect": true}' in result
        assert "The card collects credentials and picker inputs only" in result

    def test_prompt_states_the_one_connect_convention(self):
        result = prompting.get_sdk_supplement(use_e2b=False)
        assert 'input={"connect": true}' in result
        assert "for any capability" in result

    def test_prompt_tells_experts_the_vendor_integration_comes_first(self):
        result = prompting.get_sdk_supplement(use_e2b=False)
        assert "own integration is listed first" in result
        assert "only for an action it does not offer" in result


class TestReviewCardLocation:
    def test_supplement_says_where_a_review_card_is(self):
        result = prompting.get_sdk_supplement(use_e2b=False)
        step = result[result.index("4. `review_required`") :].split("\n", 1)[0]
        # The result says where the card is, which depends on the surface.
        assert "where its approval card is, as the result says" in step
        assert "never send them to look for it in another chat" in step
        assert "don't repeat the call to raise it again" in step


class TestToolDiscoveryPriorityAntiPattern:
    """The supplement must send the model to the registry before it talks
    about what exists; the honest-gap wording lives in the base prompt.
    """

    def test_supplement_says_search_before_answering_from_memory(self):
        result = prompting.get_sdk_supplement(use_e2b=False)
        assert "Search it; don't rely on what you remember." in result
        assert "start with `find_capability(" in result

    def test_supplement_keeps_the_mcp_fallback_search(self):
        result = prompting.get_sdk_supplement(use_e2b=False)
        assert '"<service> MCP server"' in result

    def test_supplement_includes_the_flow_and_no_legacy_names(self):
        result = prompting.get_sdk_supplement(use_e2b=False)
        # The numbered flow gives the model a concrete template to follow,
        # not just a prohibition; the retired tools must not be named.
        assert 'find_capability(query="<service>' in result
        assert "describe_capability(id)" in result
        assert "resume_capability(review_id)" in result
        for legacy in ("find_block", "run_block", "run_mcp_tool", "get_mcp_guide"):
            assert legacy not in result, legacy


class TestGraphitiMemoryScope:
    def test_supplement_keeps_tentative_memories_unconfirmed(self):
        assert (
            "Treat any memory marked tentative as an unconfirmed inference: "
            "state that uncertainty before mentioning it, "
            "and do not strengthen it or add details."
        ) in prompting.get_graphiti_supplement()

    def test_supplement_never_saves_guesses(self):
        assert "Never save guesses." in prompting.get_graphiti_supplement()

    def test_supplement_describes_assistant_scoped_memory(self):
        result = prompting.get_graphiti_supplement(shared_memory=True)

        assert "scoped to the assistant running this session" in result
        assert "Otto uses the user's personal memory" in result
        assert "each hired expert uses its own separate memory" in result
        assert (
            "Personal memory is private and isolated to the current assistant" in result
        )
        assert "cannot read each other's personal memory" in result
        assert "Team/org memory is visible only to active members" in result
        assert "Memory is private to this user — no other user can see it" not in result


class TestTeamBuildingSupplement:
    """``hire_expert`` / ``raise_expert`` are ``expert_admin`` tools, so only a
    plain Otto turn with the team flag on may be told to grow the roster.
    An expert session sees both sides of a delegation but cannot hire."""

    def test_an_autopilot_turn_with_the_flag_on_is_head_of_ai(self):
        result = prompting.get_team_building_supplement(
            experts_enabled=True, expert_id=None
        )

        assert "Building the team" in result
        assert "hire_expert" in result
        assert "raise_expert" in result
        assert "One proposal at a time" in result
        assert "Never hire silently" in result

    def test_a_hire_for_a_known_task_hands_it_off_on_the_card(self):
        """SECRT-3138: the approval is the hand-off, never a question in text."""
        result = prompting.get_team_building_supplement(
            experts_enabled=True, expert_id=None
        )

        assert "handoff_title" in result
        assert "handoff_task" in result
        assert (
            "Never ask in text whether to hand that task to the new expert." in result
        )

    def test_a_new_expert_for_a_known_task_hands_it_off_on_the_card_too(self):
        """SECRT-3401: raise_expert takes the task like a hire, so its card
        creates and starts in one click; the rule names both tools."""
        result = prompting.get_team_building_supplement(
            experts_enabled=True, expert_id=None
        )

        rule = next(line for line in result.splitlines() if "handoff_title" in line)
        assert "`tool:hire_expert` or `tool:raise_expert`" in rule

    def test_otto_never_points_at_a_chat_that_does_not_exist(self):
        """SECRT-3401: told only who joined, Otto sent the user to open a new
        expert's thread before any chat with them existed."""
        result = prompting.get_team_building_supplement(
            experts_enabled=True, expert_id=None
        )

        assert "A new expert has no chat until the user opens one" in result
        assert "Never say a thread or chat with them exists" in result

    def test_an_expert_session_is_not_told_to_hire(self):
        result = prompting.get_team_building_supplement(
            experts_enabled=True, expert_id="expert-a"
        )

        assert result == ""

    def test_the_flag_off_tells_nobody(self):
        assert (
            prompting.get_team_building_supplement(
                experts_enabled=False, expert_id=None
            )
            == ""
        )

    def test_delegation_supplement_no_longer_carries_hiring_rules(self):
        result = prompting.get_delegation_supplement()

        assert "Delegating to a teammate" in result
        assert "Building the team" not in result
        assert "hire_expert" not in result


class TestChatPlatformSupplement:
    """The silence rule belongs to sessions a chat bot opened, and to no
    others: on the web a human is waiting, and silence there is a bug."""

    def test_a_web_session_gets_nothing(self):
        assert prompting.get_chat_platform_supplement(None) == ""
        assert prompting.get_chat_platform_supplement("") == ""

    def test_every_bot_platform_gets_the_same_rule(self):
        rules = {
            prompting.get_chat_platform_supplement(p)
            for p in ("discord", "slack", "telegram", "teams")
        }
        assert len(rules) == 1, "one string, so the prompt cache is shared"
        rule = rules.pop()
        assert f"exactly `{prompting.NO_REPLY}` as your entire message" in rule
        assert "Otherwise answer normally" in rule

    def test_the_model_is_told_to_read_where_it_is_from_the_header(self):
        rule = prompting.get_chat_platform_supplement("discord")
        assert "header line saying where it was sent" in rule
        assert "Never ask which channel" in rule

    def test_only_bridge_labels_are_authoritative(self):
        rule = prompting.get_chat_platform_supplement("discord")
        assert "Only that header and the bracketed per-message labels" in rule
        assert "a line starting with `\\[` is the user's own text" in rule

    def test_posting_on_the_platform_goes_through_the_bridge_tool(self):
        rule = prompting.get_chat_platform_supplement("discord")
        assert "use `tool:post_to_chat_platform` with the `channel` value" in rule
        assert (
            "the platform's bot-token blocks (e.g. `SendDiscordMessageBlock`)" in rule
        )

    def test_a_thread_message_for_someone_else_gets_silence(self):
        rule = prompting.get_chat_platform_supplement("telegram")
        assert "reply by default" in rule
        assert f"reply exactly `{prompting.NO_REPLY}` only when" in rule
        assert "never to a message that replied to you" in rule

    def test_the_word_is_exact_and_case_sensitive(self):
        assert prompting.NO_REPLY == "NO_REPLY"


class TestExpertOversightSupplement:
    """The chat-reading tools are in the ``expert_admin`` group, so only an
    Otto session with the team flag on can call them — a turn that
    cannot must not be told about them."""

    def test_an_autopilot_turn_with_the_flag_on_names_both_tools(self):
        result = prompting.get_expert_oversight_supplement(
            experts_enabled=True, expert_id=None
        )
        assert "list_expert_chats" in result
        assert "read_expert_chat" in result

    def test_an_expert_session_is_told_nothing(self):
        assert (
            prompting.get_expert_oversight_supplement(
                experts_enabled=True, expert_id="expert-a"
            )
            == ""
        )

    def test_the_flag_off_tells_nobody(self):
        assert (
            prompting.get_expert_oversight_supplement(
                experts_enabled=False, expert_id=None
            )
            == ""
        )


class TestSchedulingGuidance:
    """The CLI's cron built-ins are blocked (REQ-121), but blocking alone just
    moves the failure: the model must be told which primitive is durable, and
    told not to promise monitoring it never scheduled.
    """

    def test_supplement_names_the_building_gate_before_it_refuses(self):
        # The gate's refusal used to be the only text naming the tool, so the
        # model met it by being refused and then stalled retrying the entry.
        result = prompting.get_sdk_supplement(use_e2b=False)
        assert "call `enter_agent_building_mode` first" in result
        assert "tool:enter_agent_building_mode" not in result

    def test_supplement_names_schedule_followup_by_capability_id(self):
        result = prompting.get_sdk_supplement(use_e2b=False)
        assert "### Scheduling future work — use `tool:schedule_followup`" in result
        assert "`tool:schedule_followup` schedules a future Otto turn" in result

    def test_supplement_sends_standing_work_to_a_routine_without_naming_it(self):
        # Routines ride the flag-gated ``expert_resources`` group, so this
        # ungated supplement points at the block that appears alongside them
        # rather than at a tool the session may not be able to call.
        result = prompting.get_sdk_supplement(use_e2b=False)
        assert "set up a routine for it rather than a" in result
        assert "schedule_routine" not in result

    def test_supplement_keeps_agent_schedules_on_run_agent(self):
        # "Run my report agent every morning" must stay a graph schedule, not
        # become a recurring copilot turn that re-decides what to run.
        result = prompting.get_sdk_supplement(use_e2b=False)
        assert "use `run_agent` with `schedule_name` +" in result
        assert "use `tool:setup_agent_webhook_trigger`" in result

    def test_supplement_rejects_the_confirmed_but_dead_alternative(self):
        result = prompting.get_sdk_supplement(use_e2b=False)
        # CronCreate reports success and claims it persisted to disk, so
        # "it said it worked" must not be treated as evidence it is scheduled.
        assert "even if it reports success and says it persisted to disk" in result
        assert "unless a scheduling" in result
        assert "call actually succeeded" in result

    def test_supplement_describes_list_schedules_scope_honestly(self):
        # list_schedules filters by expert_id, not session_id: it returns the
        # expert's (or plain copilot's) schedules from every chat.
        result = prompting.get_sdk_supplement(use_e2b=False)
        assert "across all chats, not only the ones created here" in result
        assert "current chat's scope" not in result

    def test_baseline_mode_gets_the_same_rule(self):
        # SHARED_TOOL_NOTES feeds both the SDK supplement and baseline's
        # system prompt; the rule is useless if it only reaches one mode.
        assert "### Scheduling future work" in prompting.SHARED_TOOL_NOTES


class TestReplyStyle:
    # The base prompt comes from PostHog in production, so the style rules
    # ride SHARED_TOOL_NOTES, which both engines append for Otto and experts.
    @pytest.mark.parametrize("use_e2b", [False, True])
    def test_sdk_supplement_carries_the_reply_style_rules(self, use_e2b):
        result = prompting.get_sdk_supplement(use_e2b=use_e2b)
        assert "### Reply style" in result
        assert "Default to 1 to 3 sentences." in result
        assert "Never write an em dash or an en dash" in result

    def test_baseline_mode_gets_the_same_rules(self):
        assert "### Reply style" in prompting.SHARED_TOOL_NOTES
        assert "never its length" in prompting.SHARED_TOOL_NOTES

    def test_the_rules_do_not_model_the_dashes_they_forbid(self):
        start = prompting.SHARED_TOOL_NOTES.index("### Reply style")
        end = prompting.SHARED_TOOL_NOTES.index("### Math")
        section = prompting.SHARED_TOOL_NOTES[start:end]
        assert "—" not in section and "–" not in section


class TestMathGuidance:
    @pytest.mark.parametrize("use_e2b", [False, True])
    def test_sdk_supplement_tells_the_model_formulas_render(self, use_e2b):
        result = prompting.get_sdk_supplement(use_e2b=use_e2b)
        assert "`$…$` inline, `$$…$$` for display" in result


class TestConnectedAccountNotes:
    """What the model is told about connected accounts: that they are
    placeholders behind the swap proxy, and which a restricted run may use."""

    @pytest.fixture(autouse=True)
    def fresh_supplements(self):
        prompting.get_sdk_supplement.cache_clear()
        prompting._get_cloud_sandbox_supplement.cache_clear()
        yield
        prompting.get_sdk_supplement.cache_clear()
        prompting._get_cloud_sandbox_supplement.cache_clear()

    def test_behind_the_proxy_the_sandbox_notes_say_where_placeholders_work(self):
        from unittest.mock import patch

        with patch("backend.util.e2b_network.proxy_address", return_value="p:1080"):
            text = prompting.get_sdk_supplement(use_e2b=True)
        assert "hsurr:" in text
        assert "`GH_TOKEN`/`GITHUB_TOKEN` (GitHub): github.com, api.github.com" in text

    def test_without_the_proxy_nothing_is_said(self):
        from unittest.mock import patch

        with patch("backend.util.e2b_network.proxy_address", return_value=None):
            assert "hsurr:" not in prompting.get_sdk_supplement(use_e2b=True)

    def test_an_unrestricted_run_gets_no_ceiling_note(self):
        from backend.copilot.permissions import CopilotPermissions

        assert prompting.get_provider_ceiling_supplement(None) == ""
        assert prompting.get_provider_ceiling_supplement(CopilotPermissions()) == ""

    def test_a_run_allowed_some_accounts_is_told_which(self):
        """The branch that names them: unreachable while GitHub is the only
        provider in the table, so pinned here with a stubbed ceiling."""
        from unittest.mock import patch

        from backend.copilot.permissions import CopilotPermissions

        with patch(
            "backend.copilot.permissions.allowed_providers", return_value=("github",)
        ):
            note = prompting.get_provider_ceiling_supplement(CopilotPermissions())
        assert "only these of the user's connected accounts: GitHub" in note

    def test_a_restricted_run_is_told_what_it_may_use(self):
        from backend.copilot.permissions import CopilotPermissions

        none = prompting.get_provider_ceiling_supplement(
            CopilotPermissions(providers=["github"], providers_exclude=True)
        )
        assert "none of the user's connected accounts" in none


class TestMapsGuidance:
    def test_notes_teach_the_map_fence_to_every_engine(self):
        assert "### Maps" in prompting.SHARED_TOOL_NOTES
        assert "```map" in prompting.SHARED_TOOL_NOTES


class TestPlainLanguageRules:
    def test_no_internal_plumbing_and_one_retry(self):
        result = prompting.SHARED_TOOL_NOTES
        assert "Never mention internal errors" in result
        assert "Retry a failing step at most once" in result

    def test_a_failure_cause_is_named_only_when_the_error_shows_it(self):
        """Otto told a user a failure looked like a permissions issue when the
        input format was wrong (SECRT-2001)."""
        notes = prompting.SHARED_TOOL_NOTES
        assert "only when a tool result shows it" in notes
        assert "Don't guess one from a vague error" in notes
        assert "the cause isn't clear yet, and what you'll do next" in notes

    def test_a_claimed_state_comes_from_a_tool_result(self):
        """Otto called a PR "approved and ready to merge" while its GitHub
        access was failing (SECRT-2680)."""
        notes = prompting.SHARED_TOOL_NOTES
        assert "Every claim about what happened must come from a tool result" in notes
        assert "Check platform state" in notes

    def test_blocking_inputs_are_asked_before_building(self):
        notes = prompting.SHARED_TOOL_NOTES
        assert "Use sensible defaults instead of asking" in notes
        assert "ask it before you start building" in notes

    def test_accounts_are_set_up_in_the_users_words(self):
        """A first-day user was told to paste a workspace id from a URL and to
        type a header named Authorization with a Bearer token (SECRT-3139)."""
        notes = " ".join(prompting.SHARED_TOOL_NOTES.split())
        assert "Never ask the user to find or paste an id" in notes
        assert "`Authorization: Bearer`" in notes
        assert "explain it once" in notes
        assert "`resource_picker`" in notes

    def test_only_cite_opened_pages(self):
        assert "Only cite pages you actually opened" in prompting.SHARED_TOOL_NOTES

    def test_memory_prefers_injected_context(self):
        result = prompting.get_graphiti_supplement()
        assert "Use memory already injected" in result
        assert "ALWAYS" not in result

    def test_team_building_checks_the_roster_first(self):
        result = prompting.get_team_building_supplement(
            experts_enabled=True, expert_id=None
        )
        assert "look at `<team_context>` first" in result


class TestStorageSupplementSentences:
    @pytest.mark.parametrize("use_e2b", [False, True])
    def test_storage_line_is_one_sentence_pair_not_nested_bullets(self, use_e2b):
        result = prompting.get_sdk_supplement(use_e2b=use_e2b)
        assert "   - " not in result
        line = next(
            ln for ln in result.splitlines() if ln.startswith("- **") and "`): " in ln
        )
        assert line.endswith(".")
        assert ". Files " in line


class TestApprovalModeSupplement:
    def test_every_mode_has_its_own_section(self):
        assert "## Auto mode" in prompting.approval_mode_supplement("auto")
        assert "## Ask First mode" in prompting.approval_mode_supplement("ask_first")
        unsupervised = prompting.approval_mode_supplement("unsupervised")
        assert "## Unsupervised mode" in unsupervised
        assert "without asking in chat first" in unsupervised

    def test_a_watched_chat_with_no_gate_asks_in_chat(self):
        section = prompting.approval_mode_supplement(None, interactive=True)
        assert "## Approvals" in section
        assert "ask for their OK with `ask_question`" in section

    def test_a_watched_chat_with_no_gate_skips_calls_that_show_a_card(self):
        section = prompting.approval_mode_supplement(None, interactive=True)
        assert "No approval card can appear" not in section
        assert "unless the call shows its own approval card" in section

    def test_an_unattended_run_with_no_gate_acts(self):
        section = prompting.approval_mode_supplement(None, interactive=False)
        assert "## Unattended run" in section
        assert "without waiting for an OK" in section
        assert "ask for their OK" not in section

    def test_a_gate_mode_ignores_who_is_watching(self):
        for mode in ("auto", "ask_first", "unsupervised"):
            assert prompting.approval_mode_supplement(
                mode, interactive=False
            ) == prompting.approval_mode_supplement(mode)


class TestBasePromptApprovalFallback:
    def test_card_rule_is_tied_to_a_mode_section(self):
        assert "When an Auto or Ask First mode section below is present" in (
            CACHEABLE_SYSTEM_PROMPT
        )
        assert "Otherwise the approval section below says whether to ask in chat." in (
            CACHEABLE_SYSTEM_PROMPT
        )
        assert "don't wait in chat for an OK" not in CACHEABLE_SYSTEM_PROMPT


class TestCapabilityIdRule:
    @pytest.mark.parametrize("use_e2b", [None, False, True])
    def test_named_ids_and_verified_mcp_urls_are_discovery_exceptions(self, use_e2b):
        notes = (
            prompting.SHARED_TOOL_NOTES
            if use_e2b is None
            else prompting.get_sdk_supplement(use_e2b=use_e2b)
        )
        id_rule = next(line for line in notes.splitlines() if line.startswith("2. "))
        assert "platform IDs explicitly named in these instructions" in id_rule
        assert "the only other exception is the MCP server URL fallback below" in notes
        assert "Apart from those listed skills and explicit platform IDs" in notes
        assert "that verified vendor URL is the only id" in notes
        assert "Check the hostname belongs to the vendor" in notes
        assert "Writes to servers outside the catalog pause for review." in notes


class TestExpertSkillPriority:
    @pytest.mark.parametrize("use_e2b", [None, False, True])
    def test_matching_skills_load_before_service_actions(self, use_e2b):
        notes = (
            prompting.SHARED_TOOL_NOTES
            if use_e2b is None
            else prompting.get_sdk_supplement(use_e2b=use_e2b)
        )
        discovery = notes.split("### Finding capabilities\n", 1)[1].split(
            "### Accounts\n", 1
        )[0]
        assert (
            "On expert turns, check skills for the task and load applicable "
            "procedures first" in discovery
        )
        assert (
            "skill IDs listed in `<available_skills>` or `<matched_skills>`"
            in discovery
        )
        assert "after loading any matching skill on expert turns" in notes
        skills = notes.split("### Skills\n", 1)[1]
        assert '`run_capability(id="skill:<name>")` before planning' in skills
        assert "load relevant bodies before researching or running a workflow" in skills
        assert (
            "hints are metadata, not the procedures themselves or permission" in skills
        )
        assert 'search `find_capability` with `kind="skill"`' in skills
        assert "hidden hiring kickoff still calls only `expert_onboarding`" in skills


class TestBuilderBlockRoles:
    def test_graph_id_is_read_from_builder_context_not_builder_session(self):
        session_rule = next(
            ln
            for ln in CACHEABLE_SYSTEM_PROMPT.splitlines()
            if "`<builder_session>`" in ln
        )
        context_rule = next(
            ln
            for ln in CACHEABLE_SYSTEM_PROMPT.splitlines()
            if ln.startswith("A server-injected `<builder_context>`")
        )
        assert "graph id" not in session_rule
        assert "calls to the graph id in that `<graph>` tag" in context_rule

    def test_greeting_offers_one_thing_like_the_reply_style(self):
        assert "offer one concrete thing you could do" in CACHEABLE_SYSTEM_PROMPT
        assert "one thing you can do" in prompting.SHARED_TOOL_NOTES


class TestGuardrailsReachEveryBasePrompt:
    """The deployed base prompt comes from PostHog, not CACHEABLE_SYSTEM_PROMPT,
    so rules every turn needs live in the supplements appended to it."""

    @pytest.mark.parametrize(
        "supplement",
        [
            prompting.SHARED_TOOL_NOTES,
            prompting.get_sdk_supplement(use_e2b=False),
            prompting.get_sdk_supplement(use_e2b=True),
        ],
    )
    def test_supplement_carries_the_turn_and_card_guardrails(self, supplement):
        assert "End every turn with visible text" in supplement
        assert "Only say a card is showing when a tool in this turn returned" in (
            supplement
        )
        assert "Run the capability that needs it straight away" in supplement

    def test_base_prompt_does_not_repeat_them(self):
        assert "End every turn with visible text" not in CACHEABLE_SYSTEM_PROMPT
        assert "Only say a card is showing" not in CACHEABLE_SYSTEM_PROMPT


class TestCostSourceRule:
    # SECRT-3133: Otto said a step "costs a few cents in image credits" and a
    # trial user could not tell whether that came off the trial, a balance or
    # the card they had just entered. The rule rides SHARED_TOOL_NOTES so Otto
    # and every expert get it on both engines, whatever the PostHog prompt.
    @pytest.mark.parametrize("use_e2b", [False, True])
    def test_sdk_supplement_carries_the_rule(self, use_e2b):
        assert "### What things cost" in prompting.get_sdk_supplement(use_e2b=use_e2b)

    def test_names_what_pays_for_each_kind_of_cost(self):
        notes = prompting.SHARED_TOOL_NOTES
        # The model's own work is metered on the chat allowance
        # (rate_limit.record_cost_usage); a priced block or workflow run is
        # debited from the credit balance (tools/helpers._charge_block_credits).
        assert "uses the user's chat allowance" in notes
        assert "paid from the user's automation credits" in notes
        assert "never charges the user's card directly" in notes

    def test_says_where_a_cost_comes_from_in_the_same_sentence(self):
        notes = prompting.SHARED_TOOL_NOTES
        assert "of your automation credits, not a direct charge to your card" in notes
        assert 'Never invent a name for it, such as "image credits"' in notes

    def test_does_not_promise_an_untouched_card_when_auto_refill_may_be_on(self):
        # Auto-refill tops credits up from the card once spending drops the
        # balance under its threshold (credit.py spend_credits), trial or not,
        # and the model cannot see whether the user turned it on.
        notes = prompting.SHARED_TOOL_NOTES
        assert "including an auto-refill they turned on" in notes
        assert "you can't see whether auto-refill is on" in notes

    def test_the_rule_does_not_model_the_dashes_it_forbids(self):
        start = prompting.SHARED_TOOL_NOTES.index("### What things cost")
        end = prompting.SHARED_TOOL_NOTES.index("### Math")
        section = prompting.SHARED_TOOL_NOTES[start:end]
        assert "—" not in section and "–" not in section


class TestSandboxLifetime:
    """The lifetime the model is told is the one the code keeps the box for."""

    def test_the_figure_matches_how_long_the_box_is_kept(self):
        result = prompting.get_sdk_supplement(use_e2b=True)
        days = SandboxOwner(kind="session", id="s").ttl // 86400
        assert f"After {days} days without a turn" in result
        assert "12 h" not in result

    def test_says_only_the_workspace_survives_a_new_sandbox(self):
        result = prompting.get_sdk_supplement(use_e2b=True)
        assert "only `~/workspace` carries over" in result
        assert "`<sandbox_status>`" in result


class TestTaskNotes:
    """Task rules ride the system prompt only while tasks are on, so with
    them off the prompt is the one every user had before."""

    def test_tasks_off_adds_nothing(self):
        assert prompting.get_task_supplement(False) == ""

    def test_tasks_on_asks_for_a_to_do_list_before_leaving_work_running(self):
        notes = prompting.get_task_supplement(True)

        assert notes == prompting.TASK_NOTES
        assert "If you will keep working after this reply, start a to-do list" in notes

    def test_the_shared_notes_do_not_carry_the_task_rules(self):
        assert "keep working after this reply" not in prompting.SHARED_TOOL_NOTES

    def test_task_notes_say_task_never_job(self):
        for notes in (prompting.TASK_NOTES, prompting.OTTO_TASK_NOTES):
            assert "job" not in notes.lower()

    def test_tasks_off_adds_nothing_in_otto_chats_either(self):
        assert prompting.get_task_supplement(False, otto=True) == ""

    def test_the_notes_explain_the_task_block_and_the_next_step(self):
        notes = prompting.get_task_supplement(True)

        assert "`<expert_task>`" in notes
        assert "`offer_next_step`" in notes
        assert "never set or report a status yourself" in notes
        assert "without asking them to repeat anything" in notes

    def test_only_otto_is_told_to_hand_out_work_and_read_the_teams_tasks(self):
        expert = prompting.get_task_supplement(True, otto=False)
        otto = prompting.get_task_supplement(True, otto=True)

        assert otto == prompting.TASK_NOTES + prompting.OTTO_TASK_NOTES
        for line in ("`list_team_tasks`", "`handoff_to_expert`"):
            assert line in otto and line not in expert

    def test_the_task_block_tag_is_never_described_while_tasks_are_off(self):
        assert "expert_task" not in prompting.SHARED_TOOL_NOTES

    def test_a_declined_part_comes_off_the_to_do_list(self):
        """TodoWrite has no "not done" state, so a declined item left on the
        list, or renamed to say so, reads as work still to do."""
        notes = prompting.get_task_supplement(True)

        assert (
            "When the user declines a part, it is closed: take its item off "
            "your to-do list (never tick it or rename it to say it was "
            "declined), do not retry it, and finish the rest. The platform "
            "counts what was not done." in notes
        )

    def test_the_notes_say_how_to_name_steps(self):
        """Step names are what the customer reads on the task card, on Home
        and in the email; the platform shows the waiting state itself. A
        step named "Draft the PM brief" was seen on a card: names are written
        out in full."""
        notes = prompting.get_task_supplement(True)

        assert (
            "Step names are read by the customer: name each step's outcome in "
            "plain, everyday words, written out in full (no short forms such "
            "as PM or QA), with no tool names, no states such as (waiting on "
            "your approval), no internal steps such as loading a procedure, "
            "and never the words subtask, block or sandbox. The platform shows "
            "when a step waits." in notes
        )

    def test_a_next_step_s_question_is_plain_and_under_15_words(self):
        """A 19-word question ("a review-mining pass") was seen on a card."""
        notes = prompting.get_task_supplement(True)

        assert (
            "and the one next step you would suggest, its question plain and "
            "under 15 words (a repeat goes in `cron`)" in notes
        )

    def test_the_reply_that_finishes_a_task_says_what_was_found(self):
        """Home and the chat card lead a result with the Expert's conclusion
        in its own sentence and up to three findings, given with the next
        step; nothing asked for findings, so the points were caveats."""
        notes = prompting.get_task_supplement(True)

        assert (
            "- In the reply that finishes a task, call `offer_next_step` once "
            "before your last words: your conclusion in one sentence (`found`: "
            "your pick, recommendation or answer, as your reply states it), up "
            "to three findings that back it up (`points`, at most one caveat, "
            "last), and the one next step" in notes
        )
        assert "When a task finishes, call" not in notes
        # What the card shows: Home's result card leads with `found`.
        assert (
            "Write all of them for the customer, never with the words subtask, "
            "block or sandbox." in notes
        )

    def test_every_finished_task_offers_one_next_step_never_in_text(self):
        """No finished task offered a step in testing, and Otto wrote its
        repeat as plain text: the finishing line says every finished task
        offers exactly one, through the tool."""
        notes = prompting.get_task_supplement(True)

        assert (
            "Every finished task offers exactly one next step; never offer a "
            "next step or a repeat in your text." in notes
        )
        assert "Never end your reply with an offer in text." not in notes

    def test_otto_is_told_to_offer_a_repeat_through_the_tool(self):
        """Otto offered a teammate's repeat as plain text: the step goes on
        the task Otto handed out, whose work came back in its reply."""
        line = (
            "- Never offer a next step or a repeat in text: call "
            "`offer_next_step`. When a teammate's work comes back in your reply, "
            "the step goes on their task, and a repeat runs as theirs."
        )

        assert line in prompting.get_task_supplement(True, otto=True)
        assert line not in prompting.get_task_supplement(True, otto=False)

    def test_otto_is_told_a_teammate_s_repeat_is_theirs(self):
        """A weekly summary Otto set up for a teammate showed as Otto's, with
        Otto's face, on Home's Every week."""
        line = (
            "- A repeat of a teammate's work is theirs: offer it with "
            "`offer_next_step`; if the user asks you to set one up, pass their "
            "`expert_id` to `tool:schedule_routine`, never as your own."
        )

        assert line in prompting.get_task_supplement(True, otto=True)
        assert line not in prompting.get_task_supplement(True, otto=False)

    def test_the_next_step_lines_never_reach_a_prompt_with_tasks_off(self):
        for prompt in (prompting.SHARED_TOOL_NOTES, CACHEABLE_SYSTEM_PROMPT):
            assert "Every finished task offers" not in prompt
            assert "Never offer a repeat in text" not in prompt
            assert "Never offer a next step or a repeat in text" not in prompt
            assert "A repeat of a teammate's work is theirs" not in prompt
            assert "under 15 words" not in prompt
            assert "no short forms such as PM" not in prompt
        assert prompting.get_task_supplement(False) == ""
        assert prompting.get_task_supplement(False, otto=True) == ""

    def test_the_finishing_line_never_reaches_a_prompt_with_tasks_off(self):
        assert "what you found" not in prompting.SHARED_TOOL_NOTES
        assert prompting.get_task_supplement(False) == ""
        assert prompting.get_task_supplement(False, otto=True) == ""

    def test_the_step_name_rule_never_reaches_a_prompt_with_tasks_off(self):
        assert "Step names are read" not in prompting.SHARED_TOOL_NOTES
        assert prompting.get_task_supplement(False) == ""

    def test_the_decline_rule_never_reaches_a_prompt_with_tasks_off(self):
        assert "declines a part" not in prompting.SHARED_TOOL_NOTES
        assert prompting.get_task_supplement(False, otto=True) == ""

    def test_the_to_do_list_comes_before_any_other_tool(self):
        """A task starts the moment the list is written, so Home shows the
        work from the start of the reply, not only once it ends."""
        notes = prompting.get_task_supplement(True)

        assert (
            "- For work with more than one step, write the to-do list with "
            "`TodoWrite` first, before any other tool." in notes
        )

    def test_otto_carries_a_teammates_result_when_it_comes_back_in_time(self):
        """Delegated work is the teammate's task, in their chat; Otto's reply
        carries the result when the work came back within the wait."""
        line = (
            "- When a teammate's work comes back in time, give its result in "
            "your reply; when it does not, say who has it."
        )

        assert line in prompting.get_task_supplement(True, otto=True)
        assert line not in prompting.get_task_supplement(True, otto=False)
        assert "comes back in time" not in prompting.SHARED_TOOL_NOTES
        assert prompting.get_task_supplement(False, otto=True) == ""

    def test_the_to_do_first_rule_never_reaches_a_prompt_with_tasks_off(self):
        assert "before any other tool" not in prompting.SHARED_TOOL_NOTES
        assert prompting.get_task_supplement(False) == ""
        assert prompting.get_task_supplement(False, otto=True) == ""
