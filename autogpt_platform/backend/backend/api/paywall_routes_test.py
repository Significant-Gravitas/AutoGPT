"""Every REST route either checks the paywall or is listed here as open.

An account without a plan may still sign in, pay, finish onboarding, read and
tidy what it already has, and leave. Anything that runs compute, calls an
outside service or stores new files or rows checks ``enforce_payment_paywall``.
A new route fails ``test_every_route_checks_the_paywall_or_is_listed_open``
until it does one or the other.
"""

from contextlib import asynccontextmanager

import fastapi.testclient
import pytest
from autogpt_libs.auth import get_request_context, requires_admin_user
from autogpt_libs.auth.jwt_utils import get_jwt_payload
from fastapi.dependencies.models import Dependant
from fastapi.routing import APIRoute

from backend.api.rest_api import app
from backend.data.entitlement import (
    enforce_organization_paywall,
    enforce_payment_paywall,
    enforce_payment_paywall_to_read,
)

# These check in the handler, or in a dependency that reads the body, because
# whether the request does paid work depends on its input: a chat's model route
# (the platform needs a plan, a ChatGPT connection needs Max via
# enforce_codex_access_http), a search with a query to embed, a skill's proposed
# change that is applied, not declined, or a preset's change that does more than
# switch its trigger off.
CHECKED_IN_HANDLER = {
    "POST /api/chat/sessions",
    "POST /api/chat/sessions/{session_id}/continue",
    "POST /api/chat/sessions/{session_id}/messages/pending",
    "POST /api/chat/sessions/{session_id}/stream",
    "POST /api/chat/speech",
    "GET /api/integrations/codex/credentials/{credential_id}/account",
    "GET /api/integrations/codex/credentials/{credential_id}/rate-limits",
    "GET /api/search/global",
    "PATCH /api/library/presets/{preset_id}",
    "POST /api/skill-learning/skills/{name}/decisions/{version_id}",
}

# These act on a chat, expert, scheduled chat or webhook they find by id, and
# check the plan of the organization it is in once they have found it, which
# may not be the one the request names. ``entitlement_architecture_test.py``
# keeps new ones off the request's check, and each one listed must refuse for
# a plan in a row of ``found_by_id_plan_e2e_test.py``.
CHECKED_AFTER_THE_LOOKUP = {
    "POST /api/chat/sessions/{session_id}/at-reset",
    "POST /api/chat/sessions/{session_id}/desktop",
    "POST /api/copilot/sessions/{session_id}/executor/recording/start",
    "POST /api/experts/{expert_id}/budget/reset",
    # Setting or resuming an expert's idle instruction starts paid work in the
    # plan of the organization the expert was hired into.
    "PUT /api/experts/{expert_id}/idle-instruction",
    "POST /api/experts/{expert_id}/idle-instruction/resume",
    "POST /api/experts/{expert_id}/computer/desktop",
    "POST /api/experts/{expert_id}/credentials",
    "POST /api/experts/{expert_id}/routines/{routine_id}/enable",
    "POST /api/experts/{expert_id}/schedules/resume",
    "PUT /api/experts/{expert_id}/skills",
    "POST /api/experts/{expert_id}/workflows",
    "POST /api/integrations/webhooks/{webhook_id}/ping",
    "POST /api/schedules/followups/{schedule_key}/cadence",
    "POST /api/schedules/followups/{schedule_key}/resume",
}

OPEN_WHILE_PAYWALLED = {
    # Signing in and managing the account, its organisations and its links.
    # The paywall offers Delete account, so its routes stay open, and so do
    # the screen and the button that keep a closed account.
    "GET /api/account/deletion",
    "POST /api/account/deletion",
    "POST /api/account/deletion/feedback",
    "POST /api/account/deletion/restore",
    "POST /api/analytics/attribution",
    "GET /api/api-keys",
    "POST /api/api-keys",
    "DELETE /api/api-keys/{key_id}",
    "GET /api/api-keys/{key_id}",
    "PUT /api/api-keys/{key_id}/permissions",
    "POST /api/api-keys/{key_id}/suspend",
    "POST /api/auth/user",
    "POST /api/auth/user/consent",
    # Recording or withdrawing cookie consent must work even while the account
    # is paywalled.
    "POST /api/auth/user/cookie-consent",
    "GET /api/auth/user/preferences",
    "POST /api/auth/user/preferences",
    "GET /api/auth/user/timezone",
    "POST /api/auth/user/timezone",
    "PUT /api/chat/transports/default",
    "GET /api/experiments/assignments",
    "GET /api/experiments/assignments/{experiment}",
    # Feedback stays open during onboarding and after a cancelled checkout.
    "POST /api/feedback-prompts/claim",
    "PATCH /api/feedback-prompts/{id}",
    "GET /api/feedback-prompts/{id}",
    "GET /api/invitations/pending",
    "POST /api/invitations/by-id/{invitation_id}/accept",
    "POST /api/invitations/by-id/{invitation_id}/decline",
    "POST /api/invitations/{token}/accept",
    "POST /api/invitations/{token}/decline",
    "GET /api/invitations/{token}/details",
    "DELETE /api/memory",
    "GET /api/memory/experts/{expert_id}/facts",
    "DELETE /api/memory/experts/{expert_id}",
    "DELETE /api/memory/experts/{expert_id}/facts/{fact_uuid}",
    "GET /api/memory/experts/{expert_id}/overview",
    "GET /api/memory/facts",
    "DELETE /api/memory/facts/{fact_uuid}",
    "GET /api/memory/overview",
    "DELETE /api/memory/understanding",
    "GET /api/memory/understanding",
    "GET /api/oauth/app/{client_id:path}",
    "PATCH /api/oauth/apps/{app_id}/logo",
    "PATCH /api/oauth/apps/{app_id}/status",
    "GET /api/oauth/apps/mine",
    "POST /api/oauth/authorize",
    "POST /api/oauth/authorize/deny",
    "GET /api/orgs",
    "POST /api/orgs",
    "DELETE /api/orgs/{org_id}",
    "GET /api/orgs/{org_id}",
    "PATCH /api/orgs/{org_id}",
    "GET /api/orgs/{org_id}/aliases",
    "POST /api/orgs/{org_id}/aliases",
    "GET /api/orgs/{org_id}/invitations",
    "POST /api/orgs/{org_id}/invitations",
    "DELETE /api/orgs/{org_id}/invitations/{invitation_id}",
    "GET /api/orgs/{org_id}/members",
    "DELETE /api/orgs/{org_id}/members/{uid}",
    "PATCH /api/orgs/{org_id}/members/{uid}",
    # The Billing page says a plan is missing or has ended, so it reads while
    # refused, as does the banner.
    "GET /api/orgs/{org_id}/plan",
    "GET /api/orgs/{org_id}/plan-status",
    "POST /api/orgs/{org_id}/transfer-ownership",
    "GET /api/orgs/{org_id}/workspaces",
    "POST /api/orgs/{org_id}/workspaces",
    "DELETE /api/orgs/{org_id}/workspaces/{ws_id}",
    "GET /api/orgs/{org_id}/workspaces/{ws_id}",
    "PATCH /api/orgs/{org_id}/workspaces/{ws_id}",
    "POST /api/orgs/{org_id}/workspaces/{ws_id}/join",
    "POST /api/orgs/{org_id}/workspaces/{ws_id}/leave",
    # Orders the member's own teams in their sidebar.
    "POST /api/orgs/{org_id}/workspaces/{ws_id}/used",
    "GET /api/orgs/{org_id}/workspaces/{ws_id}/members",
    "POST /api/orgs/{org_id}/workspaces/{ws_id}/members",
    "DELETE /api/orgs/{org_id}/workspaces/{ws_id}/members/{uid}",
    "PATCH /api/orgs/{org_id}/workspaces/{ws_id}/members/{uid}",
    # A team sees, changes and stops the experts it has. Hiring, raising,
    # adding a workflow or a connection and resuming check the
    # organization's plan. The approval mode is only what new chats start on:
    # nothing acts on it until a message, and each message checks the plan.
    "GET /api/orgs/{org_id}/workspaces/{ws_id}/experts",
    "DELETE /api/orgs/{org_id}/workspaces/{ws_id}/experts/{expert_id}",
    "GET /api/orgs/{org_id}/workspaces/{ws_id}/experts/{expert_id}",
    "PATCH /api/orgs/{org_id}/workspaces/{ws_id}/experts/{expert_id}/avatar",
    "PATCH /api/orgs/{org_id}/workspaces/{ws_id}/experts/{expert_id}/budget",
    "GET /api/orgs/{org_id}/workspaces/{ws_id}/experts/{expert_id}/connections",
    "DELETE /api/orgs/{org_id}/workspaces/{ws_id}/experts/{expert_id}/connections/{credential_id}",
    "PATCH /api/orgs/{org_id}/workspaces/{ws_id}/experts/{expert_id}/mode",
    "POST /api/orgs/{org_id}/workspaces/{ws_id}/experts/{expert_id}/pause",
    "PATCH /api/orgs/{org_id}/workspaces/{ws_id}/experts/{expert_id}/profile",
    "GET /api/orgs/{org_id}/workspaces/{ws_id}/experts/{expert_id}/routines",
    "DELETE /api/orgs/{org_id}/workspaces/{ws_id}/experts/{expert_id}/routines/{routine_id}",
    "PATCH /api/orgs/{org_id}/workspaces/{ws_id}/experts/{expert_id}/routines/{routine_id}",
    "POST /api/orgs/{org_id}/workspaces/{ws_id}/experts/{expert_id}/routines/{routine_id}/disable",
    "GET /api/orgs/{org_id}/workspaces/{ws_id}/experts/{expert_id}/runs",
    "GET /api/orgs/{org_id}/workspaces/{ws_id}/experts/{expert_id}/runs/count",
    "GET /api/orgs/{org_id}/workspaces/{ws_id}/experts/{expert_id}/runs/{run_id}",
    "GET /api/orgs/{org_id}/workspaces/{ws_id}/experts/{expert_id}/runs/{session_id}/messages",
    "DELETE /api/orgs/{org_id}/workspaces/{ws_id}/experts/{expert_id}/workflows/{workflow_id}",
    "GET /api/platform-linking/links",
    "DELETE /api/platform-linking/links/{link_id}",
    "GET /api/platform-linking/platforms",
    "POST /api/platform-linking/tokens/{token}/confirm",
    "GET /api/platform-linking/tokens/{token}/info",
    "GET /api/platform-linking/user-links",
    "DELETE /api/platform-linking/user-links/{link_id}",
    "POST /api/platform-linking/user-tokens/{token}/confirm",
    # A phone registers and leaves like a browser's Web Push subscription.
    "DELETE /api/push/devices",
    "POST /api/push/devices",
    # So do the lock screen tasks it follows: a paywalled account starts no
    # turn to follow, and one that ends must still be able to leave.
    "DELETE /api/push/live-activities",
    "POST /api/push/live-activities",
    "POST /api/push/subscribe",
    "POST /api/push/unsubscribe",
    # A tab saying it is in use only decides where a notification goes.
    "POST /api/push/web-presence",
    # Reading or turning off an expert's notifications sends nothing.
    "GET /api/experts/{expert_id}/notifications",
    "PUT /api/experts/{expert_id}/notifications",
    "GET /api/store/profile",
    "POST /api/store/profile",
    # An organization's own administration, behind the org rollout gate: its
    # avatar and spend, sharing workflows with other organizations and
    # invitation resends. None runs compute.
    "GET /api/orgs/default",
    "GET /api/orgs/{org_id}/avatar/{filename}",
    "POST /api/orgs/{org_id}/avatar",
    "GET /api/orgs/{org_id}/spend",
    "GET /api/orgs/{org_id}/grants/received",
    "GET /api/orgs/{org_id}/graphs/{graph_id}/grants",
    "POST /api/orgs/{org_id}/graphs/{graph_id}/grants",
    "DELETE /api/orgs/{org_id}/graphs/{graph_id}/grants/{grant_id}",
    "POST /api/orgs/{org_id}/invitations/{invitation_id}/resend",
    # Paying, and seeing what the account is billed.
    "POST /api/chat/usage/reset",
    "GET /api/credits",
    "PATCH /api/credits",
    "POST /api/credits",
    "GET /api/credits/auto-top-up",
    "POST /api/credits/auto-top-up",
    "GET /api/credits/invoices",
    "GET /api/credits/manage",
    "GET /api/credits/pro-activation/current",
    "POST /api/credits/pro-activation/preview",
    "GET /api/credits/pro-activation/{attempt_id}",
    "POST /api/credits/pro-activation/{attempt_id}/confirm",
    "GET /api/credits/refunds",
    "GET /api/credits/subscription",
    "POST /api/credits/subscription",
    "POST /api/credits/subscription/preview",
    "GET /api/credits/transactions",
    "GET /api/credits/trial",
    "POST /api/credits/trial",
    "POST /api/credits/trial/cancel",
    "POST /api/credits/trial/confirm",
    "POST /api/credits/trial/resume",
    "POST /api/credits/{transaction_key}/refund",
    # Onboarding: the wizard, the brain dump and the plan shown beside the
    # trial (settled when the step stops waiting), all before anything is
    # paid for. The plan's hire checks the paywall.
    "GET /api/onboarding",
    "PATCH /api/onboarding",
    "GET /api/onboarding/agents",
    "GET /api/onboarding/brain-dump/detected-tools",
    "POST /api/onboarding/brain-dump/detected-tools/{slug}/dismiss",
    "DELETE /api/onboarding/brain-dump",
    "POST /api/onboarding/brain-dump/finalize",
    "GET /api/onboarding/brain-dump/intro",
    "POST /api/onboarding/brain-dump/intro/complete",
    "POST /api/onboarding/brain-dump/parts",
    "GET /api/onboarding/brain-dump/plan",
    "POST /api/onboarding/brain-dump/plan/settle",
    "GET /api/onboarding/brain-dump/recommended-experts",
    "GET /api/onboarding/brain-dump/recommended-providers",
    "GET /api/onboarding/brain-dump/recording",
    "GET /api/onboarding/brain-dump/status",
    "GET /api/onboarding/brain-dump/suggested-tasks",
    "POST /api/onboarding/brain-dump/suggested-tasks",
    "GET /api/onboarding/completed",
    "POST /api/onboarding/profile",
    "POST /api/onboarding/reset",
    "POST /api/onboarding/step",
    # The onboarding interview: a chat with Otto that runs before the plan
    # step, so before anything can be paid for. The person's own turn budget
    # (onboarding_dump.rate_limit.enforce_interview_turn_budget), counted
    # across all their interviews, one started over included, and each
    # interview's reply cap bound it instead.
    "POST /api/onboarding/brain-dump/interview",
    "POST /api/onboarding/brain-dump/interview/finish",
    # Reading the interview as it stands, for the step's talk-or-type choice:
    # it starts, greets and charges nothing.
    "GET /api/onboarding/brain-dump/interview",
    # What the interview has heard, for its ending screen: the model is asked
    # at most twice per turn of the person's, whatever reads arrive, and every
    # result is kept, so the person's turn budget, across their interviews,
    # bounds it.
    "GET /api/onboarding/brain-dump/interview/details",
    # The onboarding voice call starts before the plan step, so before anything
    # is paid for. The account's own voice budget and the platform's daily
    # voice budget bound it.
    "POST /api/onboarding/brain-dump/interview/voice",
    # The person's own call after it starts, still before the plan step:
    # reading its state, ending it from another device, and confirming or
    # retrying its hand-off, which the person's personalization budget and
    # one take per call bound.
    "GET /api/onboarding/brain-dump/interview/voice",
    "GET /api/onboarding/brain-dump/interview/voice/{call_id}",
    "POST /api/onboarding/brain-dump/interview/voice/{call_id}/end",
    "POST /api/onboarding/brain-dump/interview/voice/{call_id}/finish",
    # Reading the account's own data, or the catalog.
    "GET /api/blocks",
    "GET /api/briefings/latest",
    "GET /api/builder/blocks",
    "GET /api/builder/blocks/batch",
    "GET /api/builder/categories",
    "GET /api/builder/counts",
    "GET /api/builder/providers",
    "GET /api/builder/suggestions",
    "GET /api/chat/connections",
    "GET /api/chat/model-tiers",
    "GET /api/chat/session-groups",
    "GET /api/chat/sessions",
    "GET /api/chat/sessions/{session_id}",
    "GET /api/chat/sessions/{session_id}/at-reset",
    "GET /api/chat/sessions/{session_id}/computer",
    "GET /api/chat/sessions/{session_id}/messages/pending",
    "GET /api/chat/sessions/{session_id}/share/state",
    "GET /api/chat/sessions/{session_id}/stream",
    "GET /api/chat/suggested-prompts",
    "GET /api/chat/transports",
    "GET /api/chat/usage",
    "GET /api/copilot/executors",
    "GET /api/copilot/sessions/{session_id}/executor",
    "GET /api/desktop-preview",
    "GET /api/desktop-preview/stream",
    "GET /api/executions",
    "GET /api/executions/cost-summary",
    "GET /api/experts",
    "GET /api/experts/avatars/generations/{job_id}",
    "GET /api/experts/identities",
    "GET /api/experts/pods",
    "GET /api/experts/setup",
    "GET /api/experts/{expert_id}",
    "GET /api/experts/{expert_id}/activity",
    "GET /api/experts/{expert_id}/computer",
    "GET /api/experts/{expert_id}/credentials",
    "GET /api/experts/{expert_id}/detach-preview",
    "GET /api/experts/{expert_id}/onboarding",
    "GET /api/experts/{expert_id}/routines",
    "GET /api/experts/{expert_id}/routines/{routine_id}/runs",
    "GET /api/experts/{expert_id}/runs",
    "GET /api/graphs",
    "GET /api/graphs/{graph_id}",
    "GET /api/graphs/{graph_id}/executions",
    "GET /api/graphs/{graph_id}/executions/{graph_exec_id}",
    "GET /api/graphs/{graph_id}/schedules",
    "GET /api/graphs/{graph_id}/versions",
    "GET /api/graphs/{graph_id}/versions/{version}",
    "GET /api/home",
    "GET /api/integrations/codex/device-login/{login_id}",
    "GET /api/integrations/codex/device-login/{login_id}/status",
    "GET /api/integrations/credentials",
    "GET /api/integrations/shared-credentials",
    "GET /api/integrations/shared-credentials/{cred_id}",
    "GET /api/integrations/{provider}/credentials",
    "GET /api/integrations/{provider}/credentials/{cred_id}",
    "POST /api/integrations/{provider}/credentials/{cred_id}/picker-token",
    "GET /api/library/agents",
    "GET /api/library/agents/batch",
    "GET /api/library/agents/by-graph/{graph_id}",
    "GET /api/library/agents/favorites",
    "GET /api/library/agents/marketplace/{store_listing_version_id}",
    "GET /api/library/agents/{library_agent_id}",
    "GET /api/library/agents/{library_agent_id}/triggers",
    "GET /api/library/folders",
    "GET /api/library/folders/tree",
    "GET /api/library/folders/{folder_id}",
    "GET /api/library/presets",
    "GET /api/library/presets/{preset_id}",
    "GET /api/review/execution/{graph_exec_id}",
    "GET /api/review/pending",
    "GET /api/review/session/{chat_session_id}",
    "GET /api/review/session/{chat_session_id}/answered",
    "GET /api/routines",
    "GET /api/routines/{routine_id}/runs",
    "GET /api/schedules",
    "GET /api/schedules/followups",
    "GET /api/schedules/followups/paused",
    "GET /api/schedules/followups/{schedule_key}/cadence",
    "GET /api/skill-learning/decisions",
    "GET /api/skill-learning/history",
    "GET /api/skill-learning/skills/{name}",
    "GET /api/skill-learning/status",
    "GET /api/skills",
    "GET /api/skills/_shared",
    "GET /api/skills/{name}",
    "GET /api/skills/{name}/package",
    "GET /api/store/listings/versions/{store_listing_version_id}/graph",
    "GET /api/store/my-unpublished-agents",
    "GET /api/store/skills/submissions",
    "GET /api/store/submissions",
    "GET /api/store/submissions/live/{graph_id}",
    "GET /api/store/submissions/media/{owner_user_id}/{media_type}/{filename}",
    "GET /api/workspace/files",
    "GET /api/workspace/files/{file_id}/download",
    "GET /api/workspace/folders",
    "GET /api/workspace/storage/usage",
    # Stopping, deleting or revoking.
    "DELETE /api/chat/sessions/{session_id}",
    "DELETE /api/chat/sessions/{session_id}/folders/{folder_id}",
    "DELETE /api/chat/sessions/{session_id}/at-reset/{kind}",
    "POST /api/chat/sessions/{session_id}/cancel",
    "DELETE /api/chat/sessions/{session_id}/share",
    "DELETE /api/chat/sessions/{session_id}/stream",
    "POST /api/copilot/sessions/{session_id}/executor/recording/stop",
    "POST /api/copilot/sessions/{session_id}/executor/recording/{recording_id}/review",
    "DELETE /api/executions/{graph_exec_id}",
    "DELETE /api/experts/{expert_id}",
    # Erases what an expert learned, like DELETE /api/memory; runs nothing.
    "POST /api/experts/{expert_id}/reset",
    "DELETE /api/experts/{expert_id}/credentials/{credential_id}",
    "DELETE /api/experts/{expert_id}/workflows/{workflow_id}",
    # Reading an expert's idle instruction runs nothing; pausing or removing
    # one stops work, as switching a routine off does.
    "GET /api/experts/{expert_id}/idle-instruction",
    "POST /api/experts/{expert_id}/idle-instruction/pause",
    "DELETE /api/experts/{expert_id}/idle-instruction",
    # Switching a routine off or removing it stops work; switching one on is
    # what checks the paywall.
    "POST /api/experts/{expert_id}/routines/{routine_id}/disable",
    "DELETE /api/experts/{expert_id}/routines/{routine_id}",
    "POST /api/routines/{routine_id}/disable",
    "DELETE /api/routines/{routine_id}",
    "DELETE /api/graphs/{graph_id}",
    "DELETE /api/graphs/{graph_id}/executions/{graph_exec_id}/share",
    "POST /api/graphs/{graph_id}/executions/{graph_exec_id}/stop",
    "POST /api/integrations/codex/device-login/{login_id}/cancel",
    "DELETE /api/integrations/shared-credentials/{cred_id}",
    "DELETE /api/integrations/{provider}/credentials/{cred_id}",
    "DELETE /api/library/agents/{library_agent_id}",
    "DELETE /api/library/folders/{folder_id}",
    "DELETE /api/library/presets/{preset_id}",
    "DELETE /api/schedules/{schedule_id}",
    "POST /api/skill-learning/sources/{source_kind}/{source_ref}/exclude",
    "DELETE /api/skills/_shared/{path:path}",
    "DELETE /api/skills/{name}",
    "DELETE /api/store/submissions/{submission_id}",
    "DELETE /api/workspace/files/{file_id}",
    "DELETE /api/workspace/folders/{folder_id}",
    # Organising what the account already has: names, places, settings.
    "PATCH /api/chat/sessions/{session_id}/assign-user",
    "PUT /api/chat/sessions/{session_id}/connection",
    "PUT /api/chat/sessions/{session_id}/credential-selection",
    "POST /api/chat/sessions/{session_id}/feedback",
    "PATCH /api/chat/sessions/{session_id}/pinned",
    "POST /api/chat/sessions/{session_id}/share",
    "PATCH /api/chat/sessions/{session_id}/title",
    "POST /api/copilot/sessions/{session_id}/executor/consent",
    "POST /api/experts/pods",
    "PATCH /api/experts/{expert_id}/avatar",
    "PATCH /api/experts/{expert_id}/budget",
    "PATCH /api/experts/{expert_id}/mode",
    "PATCH /api/experts/{expert_id}/pod",
    "PATCH /api/experts/{expert_id}/soul",
    "POST /api/graphs/{graph_id}/executions/{graph_exec_id}/share",
    # Giving one's own workflow or connection to a team or the organization
    # changes its owner and runs nothing.
    "POST /api/graphs/{graph_id}/give-to-team",
    "PATCH /api/graphs/{graph_id}/settings",
    "POST /api/integrations/credentials/{cred_id}/give",
    "PATCH /api/library/agents/{library_agent_id}",
    "POST /api/library/folders",
    "POST /api/library/folders/agents/bulk-move",
    "PATCH /api/library/folders/{folder_id}",
    "POST /api/library/folders/{folder_id}/move",
    "POST /api/skill-learning/experts/{expert_id}/policy",
    "POST /api/skill-learning/skills/{name}/outcome",
    "POST /api/skill-learning/skills/{name}/policy",
    "PATCH /api/workspace/files/{file_id}",
    "POST /api/workspace/folders",
    "POST /api/workspace/folders/files/bulk-move",
    "PATCH /api/workspace/folders/{folder_id}",
    # No signed-in user to check: public pages, provider webhooks and token
    # endpoints. A webhook's runs check their owner (add_graph_execution).
    "GET /.well-known/oauth-authorization-server",
    "GET /.well-known/oauth-protected-resource/api/v2/mcp",
    "POST /api/auth/email/ban-record",
    "POST /api/auth/email/send",
    "POST /api/auth/email/suppression",
    # The OAuth clients a sign-in must use to connect, which the frontend's
    # server asks for before anyone has signed in.
    "GET /api/auth/sign-in-connection",
    # The frontend's server keeps the connection a sign-in granted. A new
    # account has no plan yet, and using the connection checks for one.
    "POST /api/auth/sign-in-connection",
    "POST /api/auth/user/preferences/from-email",
    "GET /api/chat/config/ttl",
    "GET /api/chat/schema/tool-responses",
    "POST /api/credits/stripe_webhook",
    "POST /api/email/",
    "POST /api/email/mailerlite/webhook",
    "GET /api/email/unsubscribe",
    "POST /api/email/unsubscribe",
    # A read-only preview of marketplace skills. Creating the expert checks the paywall.
    "GET /api/experts/starter-skills",
    "GET /api/experts/templates",
    "GET /api/feature-flags",
    "GET /api/integrations/providers",
    "GET /api/integrations/providers/constants",
    "GET /api/integrations/providers/enum-example",
    "GET /api/integrations/providers/names",
    "GET /api/integrations/providers/system",
    "POST /api/integrations/{provider}/webhooks/{webhook_id}/ingress",
    # A Claude Code block run's model calls, on the user's own Anthropic key and
    # authenticated by the run's relay token; the run was admitted when it started.
    "POST /api/anthropic-relay/v1/messages",
    "POST /api/anthropic-relay/v1/messages/count_tokens",
    "POST /api/oauth/introspect",
    "POST /api/oauth/revoke",
    "POST /api/oauth/register",
    "POST /api/oauth/token",
    "GET /api/platform-config",
    "GET /api/public/shared/chats/{share_token}",
    "GET /api/public/shared/chats/{share_token}/files/{file_id}/download",
    "GET /api/public/shared/chats/{share_token}/messages",
    "GET /api/public/shared/{share_token}",
    "GET /api/public/shared/{share_token}/files/{file_id}/download",
    "GET /api/push/vapid-key",
    "GET /api/store/agents",
    "GET /api/store/agents/{username}/{agent_name}",
    "GET /api/store/categories",
    "GET /api/store/creators",
    "GET /api/store/creators/{username}",
    "GET /api/store/listings/versions/{store_listing_version_id}",
    "GET /api/store/listings/versions/{store_listing_version_id}/graph/download",
    "GET /api/store/media/{user_id}/{media_type}/{filename}",
    "GET /api/store/search",
    "GET /api/store/skills",
    "GET /api/store/skills/{slug}",
    "GET /api/store/skills/{slug}/files/{path:path}",
    "GET /health",
    "GET /health/ready",
}

# One closed route per router, as the client calls it.
CLOSED_SAMPLES = [
    "GET /api/builder/search",
    "POST /api/copilot/executors/m-1/directories",
    "POST /api/experts/avatars/generations",
    "POST /api/experts/raise",
    "POST /api/files/upload",
    "POST /api/graphs",
    "POST /api/graphs/g-1/schedules",
    "GET /api/integrations/github/login",
    "POST /api/library/agents/la-1/fork",
    "PATCH /api/library/presets/p-1",
    "POST /api/library/presets/setup-trigger",
    "POST /api/mcp/discover-tools",
    "POST /api/oauth/apps/a-1/logo/upload",
    "POST /api/otto/ask",
    "POST /api/review/action",
    "GET /api/search/global?q=weekly report",
    "POST /api/skill-learning/run",
    "POST /api/skill-learning/skills/digest/decisions/v-1",
    "POST /api/skills",
    "POST /api/store/skills/submissions",
    "POST /api/store/submissions/media",
    "POST /api/workspace/files/upload",
    "GET /api/workspace/files/f-1/preview",
]
# What one is sent when its handler checks, which reads the body first.
SAMPLE_BODIES = {
    "PATCH /api/library/presets/p-1": {"name": "Orders", "is_active": False},
    "POST /api/skill-learning/skills/digest/decisions/v-1": {"action": "apply"},
}


def test_every_route_checks_the_paywall_or_is_listed_open():
    unlisted, checked_but_listed = [], []
    for key, route in _routes_with_a_user():
        checked = any(
            _depends_on(route.dependant, check)
            for check in (
                enforce_payment_paywall,
                enforce_payment_paywall_to_read,
                enforce_organization_paywall,
            )
        )
        listed = (
            key in OPEN_WHILE_PAYWALLED
            or key in CHECKED_IN_HANDLER
            or key in CHECKED_AFTER_THE_LOOKUP
        )
        if checked and listed:
            checked_but_listed.append(key)
        elif not checked and not listed:
            unlisted.append(key)

    assert not unlisted, (
        "Add Depends(enforce_payment_paywall) to these routes, or list them in "
        f"OPEN_WHILE_PAYWALLED with the reason they stay open: {sorted(unlisted)}"
    )
    assert not checked_but_listed, (
        f"These routes check the paywall, so drop them from the open lists: "
        f"{sorted(checked_but_listed)}"
    )


def test_only_what_shows_things_stays_open_in_a_read_only_organization():
    assert {
        key
        for key, route in _routes_with_a_user()
        if _depends_on(route.dependant, enforce_payment_paywall_to_read)
    } == {"GET /api/workspace/files/{file_id}/preview"}


def test_only_hiring_stays_open_to_a_person_without_a_plan_of_their_own():
    assert {
        key
        for key, route in _routes_with_a_user()
        if _depends_on(route.dependant, enforce_organization_paywall)
    } == {"POST /api/experts"}


def test_the_open_lists_name_only_routes_that_exist():
    served = {key for key, _ in _routes_with_a_user()}
    listed = (OPEN_WHILE_PAYWALLED, CHECKED_IN_HANDLER, CHECKED_AFTER_THE_LOOKUP)
    assert not set().union(*listed) - served
    assert sum(map(len, listed)) == len(set().union(*listed))


@asynccontextmanager
async def _live_access_held(*_args, **_kwargs):
    yield True


@pytest.mark.parametrize("call", CLOSED_SAMPLES)
def test_an_account_without_a_plan_gets_402_from_a_closed_route(
    call: str, mock_jwt_user, paywalled_user, mocker
):
    # Some routes resolve the caller's workspace before the paywall answers
    # (the experts router's scope check; global search checks in its handler),
    # so the caller is signed in to a workspace whose live access holds.
    mocker.patch(
        "backend.api.live_auth.live_resource_permission_barrier", _live_access_held
    )
    # Restored, not cleared: this is the real app, and the session-scoped
    # SpinTestServer fixture keeps its own get_user_id override on it.
    previous = dict(app.dependency_overrides)
    app.dependency_overrides[get_jwt_payload] = mock_jwt_user["get_jwt_payload"]
    app.dependency_overrides[get_request_context] = mock_jwt_user["get_request_context"]
    try:
        method, path = call.split(" ", 1)
        response = fastapi.testclient.TestClient(app).request(
            method, path, json=SAMPLE_BODIES.get(call)
        )
    finally:
        app.dependency_overrides.clear()
        app.dependency_overrides.update(previous)

    assert response.status_code == 402, response.text
    assert "subscription is required" in response.json()["detail"]


def _routes_with_a_user():
    for route in app.routes:
        if not isinstance(route, APIRoute):
            continue
        if _depends_on(route.dependant, requires_admin_user):
            continue
        for method in route.methods:
            yield f"{method} {route.path}", route


def _depends_on(dependant: Dependant, call) -> bool:
    return any(
        dep.call is call or _depends_on(dep, call) for dep in dependant.dependencies
    )
