"""Every PostHog event name the backend sends, in one place.

``docs/engineering/tracking-plan.md`` says what each event means, which side
sends it and which properties it carries. This module is the code half of
that plan: emitters take the name from here instead of spelling it out.
The names follow the product analytics plan ("Every Second Counts"). The
funnel ``data_index`` keys (``briefing_generated:<id>``, ...) embed the name
as a string, so a rename has to update those too.

Never change the value of a member of ``PostHogEvent``. PostHog stores the
raw string, so a rename orphans every insight, funnel and cohort built on the
old name, and past events cannot be backfilled. The one-time move to the
analytics plan's names (SECRT-2722) is the exception, and the old names are
reserved in ``posthog_events_test.py``, which pins the values so an
accidental rename fails CI.
"""

from enum import StrEnum


class PostHogEvent(StrEnum):
    """Events the backend emits today."""

    # Activation: backend/util/product_analytics.py
    AGENT_RUN_STARTED = "agent_run_started"
    AGENT_RUN_FINISHED = "agent_run_finished"
    CHAT_MESSAGE_SENT = "chat_message_sent"
    SCHEDULE_CREATED = "schedule_created"
    SCHEDULE_FIRED = "schedule_fired"
    TRIGGER_FIRED = "trigger_fired"
    INTEGRATION_CONNECTED = "integration_connected"
    CREDENTIAL_OAUTH_STARTED = "credential_oauth_started"
    CREDENTIAL_OAUTH_EXCHANGE_FAILED = "credential_oauth_exchange_failed"
    # backend/integrations/inbox_discovery/service.py: how many tools a
    # connected inbox scan found, as counts only, never their names.
    INBOX_TOOLS_DISCOVERED = "inbox_tools_discovered"

    # Experts loop: backend/util/funnel_analytics.py
    EXPERT_HIRED = "expert_hired"
    HIRE_FAILED = "hire_failed"
    WRITING_STYLE_ADDED = "writing_style_added"
    WORKFLOW_INSTALLED_ON_EXPERT = "workflow_installed_on_expert"
    EXPERT_FIRED = "expert_fired"
    # backend/api/features/experts/reset.py
    EXPERT_RESET = "expert_reset"
    EXPERT_MODE_SET_UNSUPERVISED = "expert_mode_set_unsupervised"
    BRIEFING_GENERATED = "briefing_generated"
    BRIEFING_DELIVERED = "briefing_delivered"
    # backend/api/features/onboarding_dump/plan_hire.py
    PLAN_EXPERTS_HIRED = "plan_experts_hired"

    # Chat (Autopilot): backend/copilot/tracking.py
    CHAT_TOOL_CALLED = "chat_tool_called"
    CHAT_OUTCOME = "chat_outcome"
    CHAT_LIBRARY_CHECK_OUTCOME = "chat_library_check_outcome"
    # backend/copilot/limit_tracking.py (SECRT-3411): a usage limit refused,
    # paused or queued work, from any surface.
    CHAT_BLOCKED = "chat_blocked"
    # backend/copilot/gate/shadow.py
    CHAT_READ_SCREEN_SHADOW_DECISION = "chat_read_screen_shadow_decision"
    # backend/copilot/gate/action_shadow.py
    CHAT_GATE_SHADOW_DECISION = "chat_gate_shadow_decision"
    # backend/copilot/gate/shadow_arms.py
    CHAT_GATE_SHADOW_ARM_DECISION = "chat_gate_shadow_arm_decision"
    # backend/copilot/gate/decision_events.py
    CHAT_GATE_DECISION = "chat_gate_decision"
    CHAT_GATE_CARD_ANSWERED = "chat_gate_card_answered"

    # Billing: backend/data/credit.py
    TOPUP_COMPLETED = "topup_completed"
    SUBSCRIPTION_CANCELLATION_SCHEDULED = "subscription_cancellation_scheduled"
    SUBSCRIPTION_CHANGED = "subscription_changed"
    PAYMENT_SUCCEEDED = "payment_succeeded"
    SUBSCRIPTION_TIER_RECONCILED = "subscription_tier_reconciled"

    # Trial lifecycle: backend/notifications/trial.py
    TRIAL_STARTED = "trial_started"
    TRIAL_ENDING = "trial_ending"
    TRIAL_EXPIRING = "trial_expiring"
    TRIAL_LAST_CALL = "trial_last_call"
    TRIAL_CANCELED = "trial_canceled"
    TRIAL_RESUMED = "trial_resumed"
    TRIAL_ENDED = "trial_ended"
    TRIAL_CONVERTED = "trial_converted"
    PAYMENT_FAILED = "payment_failed"

    # A paid plan's failed renewal: backend/notifications/payment_failure_analytics.py
    RENEWAL_FAILED = "renewal_failed"

    # Person properties: backend/data/posthog_lifecycle_sync.py,
    # product_analytics.set_onboarding_role,
    # product_analytics.set_onboarding_reply_step and
    # backend/notifications/posthog_audience.py. PostHog's own person-update
    # event, not a user action; keep it out of funnels.
    SET_PERSON_PROPERTIES = "$set"

    # LLM analytics (SECRT-2730): backend/copilot/feedback.py. PostHog's own
    # event for a score on a generative AI trace, named by PostHog rather
    # than the analytics plan; a thumbs up/down or copy of an AutoPilot reply.
    AI_METRIC = "$ai_metric"
    # backend/copilot/ai_spans.py (SECRT-2979): an AutoPilot reply's trace
    # root, and a tool call or expert subtask within it.
    AI_TRACE = "$ai_trace"
    AI_SPAN = "$ai_span"

    # In-app feedback prompts: backend/api/features/feedback_prompts/analytics.py
    FEEDBACK_PROMPT_SHOWN = "feedback_prompt_shown"
    FEEDBACK_PROMPT_ANSWERED = "feedback_prompt_answered"
    # backend/copilot/tools/feedback_prompts.py
    OTTO_MISTAKE_FLAGGED = "otto_mistake_flagged"

    # Key moments (SECRT-2723): backend/util/product_analytics.py
    SIGNUP_COMPLETED = "signup_completed"
    ONBOARDING_COMPLETED = "onboarding_completed"
    CHECKOUT_STARTED = "checkout_started"
    SUBSCRIPTION_ENDED = "subscription_ended"
    LISTING_ADDED_TO_LIBRARY = "listing_added_to_library"
    LISTING_DOWNLOADED = "listing_downloaded"

    # Account deletion (SECRT-2877): backend/api/features/account_deletion/.
    # Anonymous: sent with capture_anonymous, never with the user's id.
    ACCOUNT_DELETION_STARTED = "account_deletion_started"
    ACCOUNT_DELETION_FEEDBACK = "account_deletion_feedback"
    ACCOUNT_DELETION_ALTERNATIVE_CLICKED = "account_deletion_alternative_clicked"
    ACCOUNT_DELETION_COMPLETED = "account_deletion_completed"
    ACCOUNT_DELETION_KEPT = "account_deletion_kept"

    # Chat bot use: backend/data/bot_analytics.py. Anonymous too: it counts
    # workspaces, so it is sent with capture_anonymous, never with a user's id.
    BOT_WORKSPACE_USED = "bot_workspace_used"

    # Email (SECRT-2735): backend/api/features/postmark/, from Postmark's
    # webhooks for the mail the platform sends itself.
    EMAIL_DELIVERED = "email_delivered"
    EMAIL_OPENED = "email_opened"
    EMAIL_CLICKED = "email_clicked"
    EMAIL_BOUNCED = "email_bounced"
    EMAIL_COMPLAINED = "email_complained"

    # Tasks (SECRT-3924), sent only for accounts with tasks on:
    # backend/data/expert_task_analytics.py (from the task's event log, after
    # the write commits), backend/copilot/tasks/answer_analytics.py (an
    # approval answer, with where it was given),
    # backend/notifications/task_update_runner.py (the task email really
    # sent) and backend/api/features/tasks/email_opened.py (the email opened).
    EXPERT_TASK_CREATED = "expert_task_created"
    EXPERT_TASK_WAITING_STARTED = "expert_task_waiting_started"
    EXPERT_TASK_ANSWERED = "expert_task_answered"
    EXPERT_TASK_FINISHED = "expert_task_finished"
    EXPERT_TASK_STUCK = "expert_task_stuck"
    EXPERT_TASK_CANCELLED = "expert_task_cancelled"
    EXPERT_TASK_NEXT_STEP_OFFERED = "expert_task_next_step_offered"
    EXPERT_TASK_NEXT_STEP_ACCEPTED = "expert_task_next_step_accepted"
    EXPERT_TASK_EMAIL_SENT = "expert_task_email_sent"
    EXPERT_TASK_EMAIL_OPENED = "expert_task_email_opened"


class PlannedPostHogEvent(StrEnum):
    """Planned in the tracking plan and NOT emitted yet.

    Move a member into ``PostHogEvent`` in the change that starts sending it.
    """
