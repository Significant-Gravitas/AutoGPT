import json
import re
from unittest.mock import patch

import pytest
from pydantic import ValidationError

from backend.api.features.mcp.oauth_registration import (
    PREREGISTERED_APPS,
    requested_scopes,
)
from backend.copilot.capabilities.mcp_review import looks_like_write, needs_review
from backend.integrations.mcp_catalog import (
    MCPCatalogEntry,
    MCPServerMetadata,
    get_mcp_catalog,
    get_mcp_catalog_entry_for_url,
    get_mcp_effect_maps,
    mcp_tool_effect,
    parse_mcp_catalog,
    parse_mcp_effect_maps,
)


def test_catalog_loads_validated_entries():
    assert get_mcp_catalog()


# Every tool CompanyEnrich's MCP docs listed on 2026-11-17. All but
# get_current_user spend the user's CompanyEnrich credits, so they ask first.
COMPANYENRICH_BILLED_TOOLS = [
    "enrich_company",
    "enrich_company_by_properties",
    "enrich_person_email",
    "find_similar_companies",
    "get_company_by_id",
    "get_company_workforce",
    "get_person_by_id",
    "lookup_person_by_email",
    "search_companies",
    "search_people",
]


def test_companyenrich_uses_bearer_auth_and_paid_tools_require_approval():
    """CompanyEnrich needs an API key and approval for credit-consuming tools."""
    url = "https://mcp.companyenrich.com/mcp"
    entry = get_mcp_catalog_entry_for_url(url)

    assert entry is not None
    assert entry.name == "mcp_companyenrich"
    assert entry.display_name == "CompanyEnrich"
    assert entry.mcp_server.connection_mode == "hosted"
    assert entry.mcp_server.auth_methods == ["bearer"]
    assert entry.mcp_server.oauth_scopes is None
    assert (
        entry.mcp_server.documentation_url
        == "https://docs.companyenrich.com/docs/mcp-server"
    )
    effects = get_mcp_effect_maps()["mcp_companyenrich"]
    assert sorted(effects.external) == COMPANYENRICH_BILLED_TOOLS
    assert effects.read == ["get_current_user"]
    assert effects.irreversible == []
    assert mcp_tool_effect(url, "find_similar_companies") == "external"
    assert mcp_tool_effect(url, "get_current_user") == "read"
    assert mcp_tool_effect(url, "unlisted_tool") is None


def test_posthog_catalog_entry_uses_hosted_authentication():
    entry = get_mcp_catalog_entry_for_url("https://mcp.posthog.com/mcp")

    assert entry is not None
    assert entry.name == "mcp_posthog"
    assert entry.display_name == "PostHog"
    assert entry.mcp_server.icon_id == "posthog"
    assert entry.mcp_server.connection_mode == "hosted"
    assert entry.mcp_server.allow_custom_url is False
    assert entry.mcp_server.auth_methods == ["oauth", "bearer"]
    assert (
        entry.mcp_server.documentation_url
        == "https://posthog.com/docs/model-context-protocol"
    )


def test_cloudflare_catalog_entry_uses_hosted_authentication():
    entry = get_mcp_catalog_entry_for_url("https://mcp.cloudflare.com/mcp")

    assert entry is not None
    assert entry.name == "mcp_cloudflare"
    assert entry.display_name == "Cloudflare"
    assert entry.mcp_server.icon_id == "cloudflare"
    assert entry.mcp_server.connection_mode == "hosted"
    assert entry.mcp_server.allow_custom_url is False
    assert entry.mcp_server.auth_methods == ["oauth", "bearer"]
    # Its resource asks only for identity and adds scopes through step-up,
    # which we don't do. A pinned list would break sign-in once Cloudflare
    # retires one of its scopes, so take whatever it advertises.
    assert entry.mcp_server.oauth_scopes is None
    assert entry.mcp_server.oauth_request_all_scopes is True
    assert "oauth_request_all_scopes" not in entry.mcp_server.model_dump()


def test_openseo_catalog_entry_defaults_to_cloud_and_allows_self_hosting():
    entry = get_mcp_catalog_entry_for_url("https://app.openseo.so/mcp")

    assert entry is not None
    assert entry.name == "mcp_openseo"
    assert entry.display_name == "OpenSEO"
    assert entry.mcp_server.icon_id == "openseo"
    assert entry.mcp_server.connection_mode == "hosted"
    assert entry.mcp_server.server_url == "https://app.openseo.so/mcp"
    assert entry.mcp_server.allow_custom_url is True
    assert entry.mcp_server.auth_methods == ["oauth", "bearer"]
    assert entry.mcp_server.documentation_url == "https://openseo.so/docs/mcp"


def test_monid_signs_in_with_oauth_and_takes_the_scopes_its_resource_lists():
    entry = get_mcp_catalog_entry_for_url("https://mcp.monid.ai/v1")

    assert entry is not None
    assert entry.name == "mcp_monid"
    assert entry.display_name == "Monid"
    assert entry.mcp_server.icon_id == "monid"
    assert entry.mcp_server.connection_mode == "hosted"
    assert entry.mcp_server.allow_custom_url is False
    # Monid documents only browser sign-in for its MCP server.
    assert entry.mcp_server.auth_methods == ["oauth"]
    # Its resource lists the scopes to ask for, offline_access among them, so
    # pin nothing: a pinned list would go stale when Monid changes them. Ask
    # for those only, not every scope its authorization server advertises,
    # which adds public_metadata and private_metadata.
    assert entry.mcp_server.oauth_scopes is None
    assert entry.mcp_server.oauth_request_all_scopes is False
    assert entry.mcp_server.provider is None


def test_aimlapi_catalog_entry_is_filed_under_the_aiml_api_provider():
    entry = get_mcp_catalog_entry_for_url("https://mcp.aimlapi.com/mcp")

    assert entry is not None
    assert entry.name == "mcp_aimlapi"
    assert entry.display_name == "AI/ML API"
    assert entry.mcp_server.icon_id == "aiml_api"
    assert entry.mcp_server.provider == "aiml_api"
    assert entry.mcp_server.connection_mode == "hosted"
    assert entry.mcp_server.allow_custom_url is False
    assert entry.mcp_server.auth_methods == ["oauth", "bearer"]
    assert (
        entry.mcp_server.documentation_url == "https://docs.aimlapi.com/quickstart/mcp"
    )


# Every tool the server listed on 2026-12-26. The billed ones charge the user's
# AI/ML API balance, so the effect map must make each of them ask first. The two
# jev_ searches cost about $0.002 each, but searching is what the connection is
# for, so they run without asking, as AnySearch's do.
AIMLAPI_LOOKUP_TOOLS = [
    "account_balance",
    "account_usage",
    "jev_model_search",
    "jev_tool_search",
    "job_result",
    "job_status",
    "model_get",
    "models_compare",
    "models_find_best",
    "models_list",
    "models_search",
    "ping",
    "tools_inspect",
    "tools_run_status",
    "tools_search",
]
AIMLAPI_BILLED_TOOLS = [
    "audio_generate",
    "document_ocr",
    "embeddings_create",
    "image_edit",
    "image_generate",
    "llm_chat",
    "speech_generate",
    "speech_transcribe",
    "tools_run",
    "video_generate",
]


@pytest.mark.parametrize("tool", AIMLAPI_BILLED_TOOLS)
def test_aimlapi_billed_tools_are_never_mapped_as_reads(tool: str):
    assert mcp_tool_effect("https://mcp.aimlapi.com/mcp", tool) == "external"


@pytest.mark.parametrize("tool", AIMLAPI_LOOKUP_TOOLS)
def test_aimlapi_lookups_are_mapped_as_reads(tool: str):
    assert mcp_tool_effect("https://mcp.aimlapi.com/mcp", tool) == "read"


def test_aimlapi_effect_map_names_exactly_the_published_tools():
    effects = get_mcp_effect_maps()["mcp_aimlapi"]
    assert sorted(effects.read) == AIMLAPI_LOOKUP_TOOLS
    assert sorted(effects.external) == AIMLAPI_BILLED_TOOLS
    assert effects.irreversible == []


GATEWAYS = [entry for entry in get_mcp_catalog() if entry.mcp_server.gateway]


@pytest.mark.parametrize("entry", GATEWAYS, ids=lambda entry: entry.name)
def test_a_gateways_steps_name_tools_its_effect_map_knows(entry: MCPCatalogEntry):
    gateway = entry.mcp_server.gateway
    assert gateway is not None and entry.mcp_server.server_url is not None
    if gateway.steps is None:
        return
    effects = [
        mcp_tool_effect(entry.mcp_server.server_url, step.tool)
        for step in (gateway.steps.search, gateway.steps.inspect, gateway.steps.run)
    ]
    # Finding a tool never asks the user; running one is judged as a run.
    assert effects == ["read", "read", "external"]


def test_aimlapi_is_a_gateway_with_steps_and_its_catalog_reply_leaves_them_out():
    entry = get_mcp_catalog_entry_for_url("https://mcp.aimlapi.com/mcp")
    assert entry is not None
    assert entry.mcp_server.gateway is not None and entry.mcp_server.gateway.steps
    assert not {"gateway", "aliases"} & set(entry.mcp_server.model_dump())


# Every tool the server listed on 2026-11-18 to a caller with a valid key.
# search, batch_search and extract each spend a call of the key's quota, but
# searching is what the connection is for, so they run without asking, as the
# AnySearch blocks do on the same key. score (the one tool its docs leave out)
# sends ratings of the results back to AnySearch, so it asks first.
ANYSEARCH_LOOKUP_TOOLS = ["batch_search", "extract", "get_sub_domains", "search"]


def test_anysearch_takes_an_api_key_and_only_its_feedback_tool_asks():
    url = "https://api.anysearch.com/mcp"
    entry = get_mcp_catalog_entry_for_url(url)

    assert entry is not None
    assert entry.name == "mcp_anysearch"
    assert entry.display_name == "AnySearch"
    assert entry.mcp_server.icon_id == "anysearch"
    assert entry.mcp_server.provider == "anysearch"
    assert entry.mcp_server.connection_mode == "hosted"
    assert entry.mcp_server.allow_custom_url is False
    assert entry.mcp_server.auth_methods == ["bearer"]
    assert (
        entry.mcp_server.documentation_url
        == "https://www.anysearch.com/docs/mcp-install"
    )
    effects = get_mcp_effect_maps()["mcp_anysearch"]
    assert sorted(effects.read) == ANYSEARCH_LOOKUP_TOOLS
    assert effects.external == ["score"]
    assert effects.irreversible == []
    assert mcp_tool_effect(url, "search") == "read"
    assert mcp_tool_effect(url, "score") == "external"
    assert mcp_tool_effect(url, "unlisted_tool") is None


# Every tool Supabase's MCP docs listed on 2026-11-17. The reads run without
# asking. execute_sql both reads and writes, so it asks like the other changes.
SUPABASE_READ_TOOLS = [
    "generate_typescript_types",
    "get_advisors",
    "get_cost",
    "get_edge_function",
    "get_notebook",
    "get_organization",
    "get_project",
    "get_project_url",
    "get_publishable_keys",
    "get_storage_config",
    "list_branches",
    "list_edge_functions",
    "list_extensions",
    "list_migrations",
    "list_notebooks",
    "list_organizations",
    "list_projects",
    "list_storage_buckets",
    "list_tables",
    "query_logs",
    "search_docs",
]
SUPABASE_CHANGE_TOOLS = [
    "apply_migration",
    "confirm_cost",
    "create_branch",
    "create_edge_function_secret",
    "create_notebook",
    "create_project",
    "deploy_edge_function",
    "execute_sql",
    "pause_project",
    "rebase_branch",
    "restore_project",
    "run_notebook",
    "submit_feedback",
    "update_storage_config",
]
SUPABASE_IRREVERSIBLE_TOOLS = [
    "delete_branch",
    "delete_feedback",
    "delete_notebook",
    "merge_branch",
    "reset_branch",
]


def test_supabase_effect_map_names_exactly_the_published_tools():
    effects = get_mcp_effect_maps()["mcp_supabase"]
    assert sorted(effects.read) == SUPABASE_READ_TOOLS
    assert sorted(effects.external) == SUPABASE_CHANGE_TOOLS
    assert sorted(effects.irreversible) == SUPABASE_IRREVERSIBLE_TOOLS


# Every tool HubSpot's MCP docs listed on 2026-11-28. manage_aeo_prompts both
# views and creates, so it asks; manage_onboarding is left out, as its effect is not stated.
HUBSPOT_READ_TOOLS = [
    "discover_hubspot_schema",
    "get_aeo_metrics",
    "get_campaign_attribution_reports",
    "get_content_analytics_report",
    "get_conversation_channel_metadata",
    "get_crm_objects",
    "get_marketing_email_analytics",
    "get_organization_details",
    "get_properties",
    "get_social_channels",
    "get_social_post_analytics",
    "get_user_details",
    "query_crm_data",
    "read_campaign_data",
    "read_social_posts",
    "render_asset",
    "search_communications",
    "search_conversations",
    "search_crm_objects",
    "search_intent_signals",
    "search_owners",
    "search_properties",
    "tool_guidance",
]
HUBSPOT_CHANGE_TOOLS = [
    "manage_aeo_prompts",
    "manage_aeo_recommendations",
    "manage_association_labels",
    "manage_blog_post",
    "manage_campaign_objects",
    "manage_crm_objects",
    "manage_custom_object_types",
    "manage_custom_pipelines",
    "manage_custom_properties",
    "manage_landing_page",
    "manage_marketing_email",
    "manage_object_type_activations",
    "manage_object_type_renames",
    "manage_segment",
    "manage_website_page",
    "submit_feedback",
]


def test_hubspot_effect_map_names_exactly_the_published_tools():
    effects = get_mcp_effect_maps()["mcp_hubspot"]
    assert sorted(effects.read) == HUBSPOT_READ_TOOLS
    assert sorted(effects.external) == HUBSPOT_CHANGE_TOOLS
    # A published social post cannot be taken back.
    assert effects.irreversible == ["manage_social_posts"]
    assert mcp_tool_effect("https://mcp.hubspot.com", "manage_onboarding") is None


def test_mercury_money_movement_and_deletes_are_irreversible():
    effects = get_mcp_effect_maps()["mcp_mercury"]
    assert sorted(effects.irreversible) == sorted(
        [
            "requestSendMoney",
            "requestTransferMoney",
            "archiveBudget",
            "approveReimbursement",
            "cancelReimbursement",
            "denyReimbursement",
            "markReimbursementPaid",
            "deleteBooksCategorizationRule",
            "bulkDeleteBooksJournalEntries",
            "deleteBooksLedgers",
            "deleteBooksPaymentApplications",
            "createBooksClose",
        ]
    )


def test_clickup_posts_deletes_and_merges_are_irreversible():
    effects = get_mcp_effect_maps()["mcp_clickup"]
    assert sorted(effects.irreversible) == sorted(
        [
            "clickup_delete_task",
            "clickup_merge_tasks",
            "clickup_attach_task_file",
            "clickup_create_comment",
            "clickup_create_task_comment",
            "clickup_update_comment",
            "clickup_delete_comment",
            "clickup_update_document_page",
            "clickup_send_chat_message",
            "clickup_update_chat_message",
        ]
    )
    assert "clickup_execute_operator" in effects.external


def test_mixpanel_deletes_and_merges_are_irreversible():
    effects = get_mcp_effect_maps()["mcp_mixpanel"]
    assert sorted(effects.irreversible) == sorted(
        [
            "Delete-Dashboard",
            "Delete-Tag",
            "Delete-Tracking-Plan",
            "Delete-Cohort",
            "Merge-Group",
        ]
    )
    assert "Update-Feature-Flag" in effects.external


def test_mixpanel_offers_a_server_for_each_region():
    entry = next(e for e in get_mcp_catalog() if e.name == "mcp_mixpanel")
    urls = {o.label: o.url for o in entry.mcp_server.server_url_options}
    assert urls == {
        "US": "https://mcp.mixpanel.com/mcp",
        "EU": "https://mcp-eu.mixpanel.com/mcp",
        "IN": "https://mcp-in.mixpanel.com/mcp",
    }
    for url in urls.values():
        found = get_mcp_catalog_entry_for_url(url)
        assert found is not None and found.name == "mcp_mixpanel"


def test_datadog_deletes_cancels_and_outbound_actions_are_irreversible():
    effects = get_mcp_effect_maps()["mcp_datadog"]
    assert "delete_datadog_dashboard" in effects.irreversible
    assert "delete_datadog_workflow" in effects.irreversible
    assert "execute_datadog_workflow" in effects.irreversible
    assert "send_message_to_chat" in effects.irreversible
    assert "create_oncall_page" in effects.irreversible
    assert "cancel_fleet_deployment" in effects.irreversible
    every_tool = {*effects.read, *effects.external, *effects.irreversible}
    assert all(
        t in effects.irreversible
        for t in every_tool
        if t.startswith(("delete_", "cancel_"))
    )
    assert "create_datadog_monitor" in effects.external
    assert "search_datadog_logs" in effects.read


def test_datadog_offers_a_server_for_each_site():
    entry = next(e for e in get_mcp_catalog() if e.name == "mcp_datadog")
    urls = {o.label: o.url for o in entry.mcp_server.server_url_options}
    assert urls == {
        "US1": "https://mcp.datadoghq.com/v1/mcp",
        "US3": "https://mcp.us3.datadoghq.com/v1/mcp",
        "US5": "https://mcp.us5.datadoghq.com/v1/mcp",
        "EU1": "https://mcp.datadoghq.eu/v1/mcp",
        "AP1": "https://mcp.ap1.datadoghq.com/v1/mcp",
        "AP2": "https://mcp.ap2.datadoghq.com/v1/mcp",
        "UK1": "https://mcp.uk1.datadoghq.com/v1/mcp",
    }
    for url in urls.values():
        found = get_mcp_catalog_entry_for_url(url)
        assert found is not None and found.name == "mcp_datadog"


RIZAMO_URL = "https://mcp.rizamo.com/mcp"

# Tools that post, reply, send a private message or delete for good, on the
# network or in Rizamo, ask before every run. So do the ones that let Rizamo
# do it later on its own: a post given a time or the queue goes out without a
# publish_post call, and an active comment automation answers by itself.
RIZAMO_ASK_EVERY_TIME = sorted(
    [
        "create_post",
        "update_post",
        "create_comment_automation",
        "update_comment_automation",
        "publish_post",
        "reply_to_thread",
        "send_private_reply",
        "delete_post",
        "delete_comment",
        "delete_link",
        "delete_comment_automation",
        "remove_account",
    ]
)


def test_rizamo_signs_in_with_oauth_and_asks_for_a_refresh_token():
    entry = get_mcp_catalog_entry_for_url(RIZAMO_URL)
    assert entry is not None
    assert entry.name == "mcp_rizamo"
    assert entry.display_name == "Rizamo"
    assert entry.mcp_server.icon_id == "rizamo"
    assert entry.mcp_server.connection_mode == "hosted"
    assert entry.mcp_server.allow_custom_url is False
    assert entry.mcp_server.auth_methods == ["oauth", "bearer"]
    # Rizamo issues a refresh token only when offline_access is asked for.
    assert entry.mcp_server.oauth_scopes is not None
    assert "offline_access" in entry.mcp_server.oauth_scopes
    assert entry.mcp_server.oauth_request_all_scopes is False


def test_rizamo_asks_every_time_before_it_posts_replies_or_deletes():
    effects = get_mcp_effect_maps()["mcp_rizamo"]
    assert sorted(effects.irreversible) == RIZAMO_ASK_EVERY_TIME
    for tool in RIZAMO_ASK_EVERY_TIME:
        assert mcp_tool_effect(RIZAMO_URL, tool) == "irreversible"
    # Changes that can be taken back, such as hiding a comment, are external.
    assert mcp_tool_effect(RIZAMO_URL, "hide_comment") == "external"
    assert mcp_tool_effect(RIZAMO_URL, "set_queue") == "external"
    # Refreshing X metrics is billed to the team's balance.
    assert mcp_tool_effect(RIZAMO_URL, "refresh_post_metrics") == "external"
    assert mcp_tool_effect(RIZAMO_URL, "validate_post") == "read"
    assert mcp_tool_effect(RIZAMO_URL, "test_comment_automation") == "read"
    assert mcp_tool_effect(RIZAMO_URL, "unlisted_tool") is None


def test_netlify_env_var_form_and_install_changes_are_irreversible():
    effects = get_mcp_effect_maps()["mcp_netlify"]
    assert sorted(effects.irreversible) == sorted(
        [
            "netlify-project-services-updater",
            "netlify-extension-services-updater",
            "netlify-project-manage-env-vars",
            "netlify-project-manage-form-submissions",
            "netlify-project-update-project-name",
            "netlify-project-update-visitor-access-controls",
            "netlify-extension-change-extension-installation",
        ]
    )
    assert "netlify-deploy-services-updater" in effects.external
    assert "netlify-project-services-reader" in effects.read


def test_netlify_previous_server_url_still_finds_the_entry():
    entry = get_mcp_catalog_entry_for_url("https://netlify-mcp.netlify.app/mcp")
    assert entry is not None and entry.name == "mcp_netlify"
    current = get_mcp_catalog_entry_for_url("https://mcp.netlify.com/mcp")
    assert current is not None and current.name == "mcp_netlify"


def test_launchdarkly_deletes_and_experiment_stops_are_irreversible():
    effects = get_mcp_effect_maps()["mcp_launchdarkly"]
    for tool in (
        "delete-flag",
        "delete-segment",
        "start-experiment-iteration",
        "stop-experiment-iteration",
        "copy-flag-config",
    ):
        assert tool in effects.irreversible
    assert "toggle-flag" in effects.external
    assert "create-flag" in effects.external
    assert "get-flags" in effects.read
    assert "invite-members" in effects.read


def test_launchdarkly_is_connected_through_its_plain_hosted_url():
    entry = get_mcp_catalog_entry_for_url("https://mcp.launchdarkly.com/mcp")
    assert entry is not None and entry.name == "mcp_launchdarkly"
    assert entry.mcp_server.auth_methods == ["oauth"]
    assert "?" not in (entry.mcp_server.server_url or "")


def test_dial_messages_calls_and_purchases_are_irreversible():
    effects = get_mcp_effect_maps()["mcp_dial"]
    for tool in (
        "send_message",
        "reply_to_message",
        "create_group",
        "request_location",
        "place_call",
        "purchase_number",
        "delete_webhook",
    ):
        assert tool in effects.irreversible
    assert "list_messages" in effects.read


@pytest.mark.parametrize(
    "tool",
    [
        # Who can call the number, and where its calls go.
        "create_policy",
        "update_policy",
        "add_policy_entries",
        "remove_policy_entries",
        "set_number_properties",
        # Who runs a group chat.
        "promote_group_participants",
        "demote_group_participants",
        "remove_group_participants",
        # Reveals a signing secret.
        "get_webhook_secret",
    ],
)
def test_dial_access_changes_and_secrets_ask_first(tool: str):
    url = "https://getdial.ai/mcp"
    assert needs_review(tool, catalog_server=True, server_url=url)


def test_dial_is_connected_through_oauth_at_its_hosted_url():
    entry = get_mcp_catalog_entry_for_url("https://getdial.ai/mcp")
    assert entry is not None and entry.name == "mcp_dial"
    assert entry.mcp_server.auth_methods == ["oauth"]


def test_fathom_finance_sign_in_asks_for_a_token_that_can_be_refreshed():
    # The resource lists only connect-mcp, and offline_access is what makes the
    # sign-in return a refresh token.
    entry = get_mcp_catalog_entry_for_url("https://api.fathom.dev/mcp")
    assert entry is not None and entry.name == "mcp_fathom_finance"
    assert entry.mcp_server.oauth_scopes == ["connect-mcp", "offline_access"]


def test_gleantap_sign_in_asks_for_the_scopes_its_resource_leaves_out():
    entry = get_mcp_catalog_entry_for_url("https://mcp.gleantap.com/mcp")
    assert entry is not None and entry.name == "mcp_gleantap"
    resource = {"scopes_supported": ["contacts:read", "tasks:manage"]}
    server = {"scopes_supported": ["contacts:read", "tasks:manage", "tasks:read"]}
    assert "tasks:read" in requested_scopes(entry.mcp_server, resource, server)


def test_tutorcruncher_defaults_to_the_usual_address_and_takes_another():
    entry = get_mcp_catalog_entry_for_url("https://app.tutorcruncher.com/mcp")
    assert entry is not None and entry.name == "mcp_tutorcruncher"
    assert entry.mcp_server.connection_mode == "hosted"
    assert entry.mcp_server.allow_custom_url


@pytest.mark.parametrize(
    "name, url",
    [
        # Avalara's servers are on one host, so only the path tells them apart.
        ("mcp_avalara", "https://mcp.avalara.com/mcp-gateway"),
        ("mcp_avalara_avatax", "https://mcp.avalara.com/avatax"),
        ("mcp_avalara_exemption_certificates", "https://mcp.avalara.com/ecm"),
        ("mcp_bigcommerce", "https://api.bigcommerce.com/mcp"),
        ("mcp_dext", "https://app.dext.com/mcp"),
        ("mcp_dsers", "https://ai.dsers.com/mcp"),
        ("mcp_flexport", "https://mcp.flexport.com/mcp"),
        ("mcp_ottimate", "https://mcp.ottimate.com/mcp"),
        ("mcp_synder", "https://mcp.synder.com/mcp"),
        ("mcp_tabs", "https://integrators.prod.api.tabsplatform.com/mcp"),
        ("mcp_zeffy", "https://api.zeffy.com/mcp"),
    ],
)
def test_money_and_selling_services_sign_in_at_their_hosted_url(name, url):
    entry = get_mcp_catalog_entry_for_url(url)
    assert entry is not None and entry.name == name
    assert entry.mcp_server.connection_mode == "hosted"
    assert entry.mcp_server.auth_methods == ["oauth"]


def test_avalara_sign_in_asks_for_a_refresh_token():
    # Its resource lists only avalara_mcp, and its authorization server gives a
    # refresh token only when offline_access is asked for.
    for url in ("https://mcp.avalara.com/avatax", "https://mcp.avalara.com/ecm"):
        entry = get_mcp_catalog_entry_for_url(url)
        assert entry is not None
        assert entry.mcp_server.oauth_scopes == ["avalara_mcp", "offline_access"]


def test_sellerboard_asks_which_of_its_two_sites_to_connect():
    entry = next(e for e in get_mcp_catalog() if e.name == "mcp_sellerboard")
    assert entry.mcp_server.connection_mode == "custom"
    assert [option.url for option in entry.mcp_server.server_url_options] == [
        "https://mcp.sellerboard.com/mcp",
        "https://mcp.sellerboard.io/mcp",
    ]
    # Each site lists its own scopes, and only sellerboard.com has a write one.
    assert entry.mcp_server.oauth_scopes is None


@pytest.mark.parametrize(
    "name",
    [
        # Their authorization servers register only named clients or apps made
        # in advance, and each vendor documents a pasted token for other
        # clients instead.
        "mcp_buffer",
        "mcp_lofty",
        "mcp_meta_ads",
        "mcp_smartsheet",
        "mcp_wrike",
    ],
)
def test_services_without_open_client_registration_take_a_pasted_token(name):
    entry = next(e for e in get_mcp_catalog() if e.name == name)
    assert entry.mcp_server.auth_methods == ["bearer"]
    assert entry.mcp_server.oauth_scopes is None


@pytest.mark.parametrize(
    "name, url, method",
    [
        ("mcp_7shifts", "https://developers.7shifts.com/mcp", "bearer"),
        ("mcp_cisco_meraki", "https://mcp.meraki.com/mcp", "bearer"),
        ("mcp_efax", "https://mcp.efax.com/mcp", "bearer"),
        ("mcp_highergov", "https://www.highergov.com/mcp", "bearer"),
        # Limble's other documented form is two headers of its own. Basic, with the
        # Client ID and Secret as the pair, is the one this client can send.
        ("mcp_limble", "https://mcp.limblecmms.com/mcp", "basic"),
        ("mcp_stax", "https://docs.staxpayments.com/mcp", "bearer"),
    ],
)
def test_services_that_take_a_key_ask_for_it_at_their_hosted_url(name, url, method):
    entry = get_mcp_catalog_entry_for_url(url)
    assert entry is not None and entry.name == name
    assert entry.mcp_server.connection_mode == "hosted"
    assert entry.mcp_server.auth_methods == [method]


@pytest.mark.parametrize(
    "name, path, method",
    [
        ("mcp_odoo", "/mcp", "bearer"),
        ("mcp_wordpress", "/wp-json/mcp/mcp-adapter-default-server", "basic"),
    ],
)
def test_services_on_the_customers_own_address_say_what_to_enter(name, path, method):
    entry = next(e for e in get_mcp_catalog() if e.name == name)
    assert entry.mcp_server.connection_mode == "custom"
    assert entry.mcp_server.server_url is None
    assert entry.mcp_server.auth_methods == [method]
    assert f"address followed by {path}" in entry.mcp_server.setup_instructions


@pytest.mark.parametrize("name", ["mcp_limble", "mcp_wordpress"])
def test_a_basic_key_is_described_as_the_encoded_pair(name):
    # A pasted "user:password" pair is refused, so the setup text has to say so.
    entry = next(e for e in get_mcp_catalog() if e.name == name)
    assert "paste the base64 of" in entry.mcp_server.setup_instructions.lower()


def test_ergo_next_quotes_without_an_account():
    entry = get_mcp_catalog_entry_for_url("https://quote-mcp.nextinsurance.com/mcp")
    assert entry is not None and entry.name == "mcp_ergo_next"
    assert entry.mcp_server.auth_methods == ["none"]


@pytest.mark.parametrize(
    "host,url,name,provider,auth_methods",
    [
        (
            "mcp.slack.com",
            "https://mcp.slack.com/mcp",
            "mcp_slack",
            "slack",
            ["oauth", "bearer"],
        ),
        (
            "mcp.asana.com",
            "https://mcp.asana.com/v2/mcp",
            "mcp_asana",
            "asana",
            ["oauth"],
        ),
        (
            "api.xero.com",
            "https://api.xero.com/mcp/v1",
            "mcp_xero",
            "xero",
            ["oauth"],
        ),
    ],
)
def test_services_sign_in_through_the_platforms_registered_app(
    host, url, name, provider, auth_methods
):
    entry = get_mcp_catalog_entry_for_url(url)
    assert entry is not None and entry.name == name
    assert entry.mcp_server.auth_methods == auth_methods
    assert entry.mcp_server.provider == provider
    assert host in PREREGISTERED_APPS


# What https://mcp.asana.com/v2/mcp listed in tools/list on 2026-12-31.
ASANA_TOOLS = """
add_comment add_record_comment create_project create_project_confirm
create_project_confirm_populate create_project_from_template
create_project_preview_v3 create_project_status_update create_records
create_table create_task_confirm create_task_from_template
create_task_preview_v4 create_tasks delete_record delete_task get_agent
get_attachments get_items_for_portfolio get_me get_my_tasks get_notifications
get_portfolio get_portfolios get_project get_project_internal get_projects
get_record get_records get_status_overview get_table get_tables get_task
get_task_stories get_tasks get_teams get_user get_users get_workspace_agents
log_widget_event save_project_changes_confirm save_task_changes_confirm
search_objects search_objects_internal search_records search_tasks
search_tasks_preview update_notifications update_project update_records
update_table update_tasks
""".split()


def test_asana_effect_map_names_exactly_the_listed_tools():
    effects = get_mcp_effect_maps()["mcp_asana"]
    assert len(ASANA_TOOLS) == 52
    assert sorted(effects.read + effects.external + effects.irreversible) == sorted(
        ASANA_TOOLS
    )


# The tools https://developer.xero.com/documentation/guides/remote-mcp/overview/
# published as generally available on 2026-12-31.
XERO_TOOLS = """
authorise_invoice create_bank_transaction create_contact create_credit_note
create_invoice create_item create_manual_journal create_payment create_quote
create_tracking_category create_tracking_options get_connected_tenants
list_accounts list_aged_payables_by_contact list_aged_receivables_by_contact
list_bank_transactions list_contacts list_credit_notes list_invoices list_items
list_manual_journals list_organisation_details list_payments
list_profit_and_loss list_quotes list_report_balance_sheet list_tax_rates
list_tracking_categories list_trial_balance update_bank_transaction
update_contact update_credit_note update_invoice update_item
update_manual_journal update_quote update_tracking_category
update_tracking_options void_invoice
""".split()


def test_xero_effect_map_names_exactly_the_published_tools():
    effects = get_mcp_effect_maps()["mcp_xero"]
    assert len(XERO_TOOLS) == 39
    assert sorted(effects.read + effects.external + effects.irreversible) == sorted(
        XERO_TOOLS
    )


# Every user scope https://mcp.slack.com/.well-known/oauth-protected-resource
# listed on 2026-12-23.
SLACK_MCP_RESOURCE_SCOPES = """
canvases:read canvases:write channels:history channels:read channels:write
chat:write emoji:read files:read files:write groups:history groups:read
groups:write im:history im:read im:write lists:read lists:write mpim:history
mpim:read mpim:write pins:read pins:write reactions:read reactions:write
search:read.files search:read.im search:read.mpim search:read.private
search:read.public search:read.users todos:read todos:write users:read
users:read.email
""".split()
# These read or search messages in direct messages, group direct messages or
# private channels, or list who someone messages. pins:read and reactions:read
# return the message itself, in any conversation the person is in.
SLACK_PRIVATE_MESSAGE_SCOPES = {
    "groups:history",
    "im:history",
    "im:read",
    "mpim:history",
    "mpim:read",
    "pins:read",
    "reactions:read",
    "search:read.im",
    "search:read.mpim",
    "search:read.private",
}


def test_slack_sign_in_leaves_out_every_scope_that_reads_private_messages():
    entry = next(e for e in get_mcp_catalog() if e.name == "mcp_slack")
    assert SLACK_PRIVATE_MESSAGE_SCOPES < set(SLACK_MCP_RESOURCE_SCOPES)
    assert entry.mcp_server.oauth_scopes == [
        scope
        for scope in SLACK_MCP_RESOURCE_SCOPES
        if scope not in SLACK_PRIVATE_MESSAGE_SCOPES
    ]


def test_slack_sign_in_keeps_the_scopes_its_described_tools_need():
    entry = next(e for e in get_mcp_catalog() if e.name == "mcp_slack")
    assert {
        "search:read.public",
        "search:read.files",
        "search:read.users",
        "channels:history",
        "canvases:read",
        "files:read",
        "chat:write",
    } <= set(entry.mcp_server.oauth_scopes or [])


def test_stripe_key_connections_name_the_kind_of_key_to_create():
    entry = get_mcp_catalog_entry_for_url("https://mcp.stripe.com")
    assert entry is not None and entry.name == "mcp_stripe"
    assert entry.mcp_server.auth_methods == ["oauth", "bearer"]
    setup = entry.mcp_server.setup_instructions
    assert "Giving an AI agent access to operate your account" in setup
    assert "not an ordinary secret or restricted key" in setup


@pytest.mark.parametrize(
    "name, urls",
    [
        (
            "mcp_samsara",
            [
                "https://mcp.samsara.com/v2/mcp",
                "https://mcp.eu.samsara.com/v2/mcp",
                "https://mcp.ca.samsara.com/v2/mcp",
            ],
        ),
        (
            "mcp_drata",
            [
                "https://mcp.drata.com/mcp/",
                "https://mcp-euc1.drata.com/mcp/",
                "https://mcp-apse2.drata.com/mcp/",
            ],
        ),
        (
            "mcp_apicbase",
            [
                "https://mcp.apicbase.com/mcp",
                "https://mcp.au1.apicbase.com/mcp",
            ],
        ),
        (
            "mcp_vanta",
            [
                "https://mcp.vanta.com/mcp",
                "https://mcp.eu.vanta.com/mcp",
                "https://mcp.aus.vanta.com/mcp",
            ],
        ),
        (
            "mcp_lawcus",
            [
                "https://mcp.us.lawcus.com/mcp",
                "https://mcp.eu.lawcus.com/mcp",
            ],
        ),
        (
            "mcp_pandadoc",
            [
                "https://mcp.pandadoc.com/v1/mcp",
                "https://mcp.pandadoc.eu/v1/mcp",
            ],
        ),
        (
            "mcp_duda",
            [
                "https://mcp.duda.co/mcp",
                "https://mcp.eu.duda.co/mcp",
            ],
        ),
        (
            "mcp_smartsheet",
            [
                "https://mcp.smartsheet.com",
                "https://mcp.smartsheet.eu",
                "https://mcp.smartsheet.au",
            ],
        ),
        (
            "mcp_sellerboard",
            [
                "https://mcp.sellerboard.com/mcp",
                "https://mcp.sellerboard.io/mcp",
            ],
        ),
    ],
)
def test_every_regional_server_address_finds_its_service(name, urls):
    for url in urls:
        found = get_mcp_catalog_entry_for_url(url)
        assert found is not None and found.name == name


@pytest.mark.parametrize(
    "name, regions",
    [
        ("mcp_apicbase", ["Europe", "Australia"]),
        ("mcp_vanta", ["US", "EU", "Australia"]),
    ],
)
def test_a_regional_service_asks_for_its_region(name, regions):
    entry = next((e for e in get_mcp_catalog() if e.name == name), None)
    assert entry is not None, f"{name} is missing from the catalog"
    assert entry.mcp_server.connection_mode == "custom"
    assert entry.mcp_server.auth_methods == ["oauth"]
    assert [o.label for o in entry.mcp_server.server_url_options] == regions


@pytest.mark.parametrize(
    "name, url",
    [
        ("mcp_bsport", "https://public.production.bsport.io/mcp"),
        ("mcp_doorloop", "https://app.doorloop.com/mcp"),
        ("mcp_egnyte", "https://mcp-server.egnyte.com/mcp"),
        ("mcp_greenhouse", "https://mcp.greenhouse.io/mcp"),
        ("mcp_handoff", "https://api.handoff.ai/core/api/v2/mcp"),
        ("mcp_properly", "https://platform.getproperly.com/mcp"),
        # The address TeamViewer's own help page gives.
        ("mcp_teamviewer", "https://tvone-mcp.azurewebsites.net/mcp"),
        ("mcp_wheelhouse", "https://mcp.usewheelhouse.com/mcp"),
    ],
)
def test_operations_services_sign_in_at_their_hosted_url(name, url):
    entry = get_mcp_catalog_entry_for_url(url)
    assert entry is not None and entry.name == name
    assert entry.mcp_server.connection_mode == "hosted"
    assert entry.mcp_server.auth_methods == ["oauth"]


@pytest.mark.parametrize("name", ["mcp_egnyte", "mcp_greenhouse"])
def test_setup_gives_the_redirect_address_an_admin_must_allow(name):
    # Both vendors refuse an AI tool until the customer's admin adds this.
    entry = next(e for e in get_mcp_catalog() if e.name == name)
    assert (
        "https://platform.agpt.co/auth/integrations/mcp_callback"
        in entry.mcp_server.setup_instructions
    )


@pytest.mark.parametrize(
    "name, url",
    [
        ("mcp_cashfree", "https://mcp.cashfree.com/mcp"),
        ("mcp_fleetx", "https://mcp.fleetx.io/mcp"),
        ("mcp_msg91", "https://mcp.msg91.com/mcp"),
        ("mcp_salarybox", "https://mcp.salarybox.in/mcp"),
        ("mcp_shiprocket", "https://mcp.shiprocket.in/mcp"),
    ],
)
def test_indian_services_sign_in_at_their_hosted_url(name, url):
    entry = get_mcp_catalog_entry_for_url(url)
    assert entry is not None and entry.name == name
    assert entry.mcp_server.connection_mode == "hosted"
    assert entry.mcp_server.auth_methods == ["oauth"]


def test_shiprocket_setup_says_which_login_its_sign_in_page_takes():
    # The hosted connector's sign-in asks for an API user's email and password.
    entry = next(e for e in get_mcp_catalog() if e.name == "mcp_shiprocket")
    assert "API user, not your usual login" in entry.mcp_server.setup_instructions


@pytest.mark.parametrize(
    "url, tool",
    [
        # Money leaves the account or a charge is made.
        ("https://mcp.tax1099.com/mcp", "paymentFormsImportSubmit1099nec"),
        ("https://api.letsdeel.com/mcp", "contract_off_cycle_payment_create"),
        ("https://api.letsdeel.com/mcp", "invoice_adjustment_create"),
        ("https://api.letsdeel.com/mcp", "createItOrder"),
        ("https://mcp.godaddy.com", "complete_checkout"),
        ("https://mcp.godaddy.com", "create_mailbox"),
        ("https://mcp.services.syncromsp.com/mcp/stream", "charge_timer_entry"),
        ("https://mcp.services.syncromsp.com/mcp/stream", "add_invoice_line_item"),
        ("https://api.loopreturns.com/mcp", "process-return-tool"),
        ("https://mcp.facebook.com/ads", "ads_activate_entity"),
        ("https://mcp.facebook.com/ads", "ads_update_entity"),
        ("https://mcp.hospitable.com/mcp", "mark-owner-statement-as-paid"),
        ("https://mcp.pandadoc.com/v1/mcp", "documents_status_change"),
        ("https://mcp.shippo.com", "shippo_write_execute_tool"),
        ("https://mcp.ignitionapp.com/mcp", "send_invoice_to_client"),
        ("https://mcp.fieldcamp.ai/mcp", "record_payment"),
        # Marks an invoice as sent or records that a customer accepted.
        ("https://mcp.fieldcamp.ai/mcp", "update_document"),
        # A generic write proxy can reach any write, deletes included.
        ("https://mcp.scalepad.com/mcp", "execute_write"),
        ("https://mcp.katanamrp.com", "api-write"),
        ("https://agent.recruitcrm.io/mcp", "execute_tool"),
        ("https://services.leadconnectorhq.com/mcp", "execute_operation"),
        # A door opens or locks.
        ("https://mcp.hospitable.com/mcp", "lock-smartlock"),
        ("https://mcp.hospitable.com/mcp", "unlock-smartlock"),
        # A message, post or booking change reaches customers or staff.
        ("https://mcp.wrike.com/v2", "create_approval"),
        ("https://app.kit.com/mcp", "create_broadcast"),
        ("https://app.kit.com/mcp", "update_broadcast"),
        ("https://mcp.quo.com/mcp", "send-message"),
        ("https://mcp.quo.com/mcp", "start-agent-call"),
        ("https://mcp.hospitable.com/mcp", "send-reservation-message"),
        ("https://mcp.hospitable.com/mcp", "update-scheduled-message"),
        ("https://mcp.hospitable.com/mcp", "restore-scheduled-message"),
        (
            "https://mcp.mailchimp.com/mcp",
            "mailchimp_post_campaigns_id_actions_schedule",
        ),
        ("https://mcp.slack.com/mcp", "slack_send_message"),
        ("https://mcp.buffer.com/mcp", "create_post"),
        ("https://mcp.lofty.com/mcp", "send_message"),
        ("https://mcp.lofty.com/mcp", "bulk_lead_action"),
        ("https://mcp.lofty.com/mcp", "manage_sales_agent"),
        ("https://mcp.lofty.com/mcp", "manage_site_blog"),
        ("https://mcp.services.syncromsp.com/mcp/stream", "add_ticket_comment"),
        ("https://mcp.hospitable.com/mcp", "publish-owner-statement"),
        ("https://mcp.pandadoc.com/v1/mcp", "recipients_reassign"),
        ("https://mcp.smartsheet.com", "enable_workflow"),
        ("https://mcp.cal.com/mcp", "cancel_booking"),
        ("https://app.kit.com/mcp", "tag_subscriber"),
        ("https://app.kit.com/mcp", "create_sequence_email"),
        ("https://app.kit.com/mcp", "update_sequence_email"),
        ("https://app.billyforinsurance.com/mcp", "send_certificate_request"),
        ("https://mcp.pandadoc.com/v1/mcp", "documents_send"),
        ("https://mcp.jotform.com", "send_for_signature"),
        ("https://mcp.jotform.com", "assign_form"),
        ("https://mcp.jotform.com", "create_submission"),
        ("https://mcp.facebook.com/ads", "ads_ig_partnership_permission_manager"),
        ("https://mcp.ignitionapp.com/mcp", "send_proposal_to_client"),
        ("https://mcp.ignitionapp.com/mcp", "send_document_for_signature"),
        # Its "lodge" option submits the entry for approval.
        ("https://mcp.ignitionapp.com/mcp", "save_time_entry"),
        ("https://mcp.app-us1.com/http", "confirm_campaign_send"),
        ("https://mcp.app-us1.com/http", "send_whatsapp_template_message"),
        (
            "https://services.leadconnectorhq.com/mcp",
            "conversations_send-a-new-message",
        ),
        ("https://mcp.pipedrive.ai/mcp", "sendMailDraft"),
        ("https://mcp.fieldcamp.ai/mcp", "send_document_email"),
        ("https://mcp.jibble.io", "manage_people"),
        ("https://agent.recruitcrm.io/mcp", "pitch_candidate_to_contact"),
        ("https://mcp.trello.com/v1", "trelloWriteCard"),
        ("https://mcp.albiware.com/mcp", "create_note"),
        # Changing who gets submission emails can send them somewhere else.
        ("https://mcp.jotform.com", "edit_notification_email"),
        ("https://mcp.jotform.com", "configure_response_emails"),
        ("https://mcp.lofty.com/mcp", "manage_webhooks"),
        # A delete cannot be undone.
        ("https://mcp.tax1099.com/mcp", "recipientDelete"),
        ("https://mcp.smartsheet.com", "delete_rows"),
        ("https://mcp.evernote.com/mcp", "delete_note"),
        ("https://mcp.hospitable.com/mcp", "delete-task"),
        ("https://api.letsdeel.com/mcp", "timeoff_request_delete"),
        ("https://mcp.facebook.com/ads", "ads_catalog_delete_video_template"),
        ("https://api.harvestapp.com/mcp", "delete_time_entry"),
        ("https://mcp.drata.com/mcp/", "Drata_deleteVendor"),
    ],
)
def test_payments_customer_messages_and_deletes_are_irreversible(url, tool):
    assert mcp_tool_effect(url, tool) == "irreversible"


@pytest.mark.parametrize(
    "name", ["mcp_givebutter", "mcp_marginedge", "mcp_spectora", "mcp_whitespark"]
)
def test_read_only_services_map_no_writes(name):
    effects = get_mcp_effect_maps()[name]
    assert effects.read
    assert effects.external == [] and effects.irreversible == []


def test_lili_reads_everything_and_only_its_referral_link_reaches_out():
    effects = get_mcp_effect_maps()["mcp_lili"]
    assert effects.external == ["lili_get_referral_invite_url"]
    assert effects.irreversible == []
    assert "lili_get_account_summary" in effects.read


def test_paid_lookups_are_never_mapped_as_reads():
    databox = get_mcp_effect_maps()["mcp_databox"]
    assert databox.read == []
    zoominfo = get_mcp_effect_maps()["mcp_zoominfo"]
    assert "enrich_contacts" in zoominfo.external
    seekout = get_mcp_effect_maps()["mcp_seekout"]
    assert {"get_emails", "get_phones", "export_profiles"} <= set(seekout.external)
    # Tracking a package bought outside Shippo is billable, and runs through
    # the same tool as every free lookup.
    shippo = get_mcp_effect_maps()["mcp_shippo"]
    assert "shippo_read_execute_tool" in shippo.external


def test_read_only_sign_ins_request_no_write_scope():
    wisk = next(e for e in get_mcp_catalog() if e.name == "mcp_wisk")
    assert wisk.mcp_server.oauth_scopes == ["read"]
    # MarginEdge's resource lists no scopes, so it asks only for what keeps the
    # connection alive rather than every identity claim its authorization
    # server offers. Its Auth0 server issues a refresh token only when
    # offline_access is requested.
    marginedge = next(e for e in get_mcp_catalog() if e.name == "mcp_marginedge")
    assert marginedge.mcp_server.oauth_scopes == ["openid", "offline_access"]


def test_servicem8_sign_in_leaves_out_the_scope_it_refuses():
    # Its resource lists mcp and mcp_client, but its authorization server won't
    # register a client that asks for mcp_client, so sign-in can't start.
    entry = get_mcp_catalog_entry_for_url("https://api.servicem8.com/mcp")
    assert entry is not None and entry.name == "mcp_servicem8"
    assert entry.mcp_server.oauth_scopes == ["mcp"]


def test_buddy_punch_sign_in_requests_the_published_scopes_except_webhooks():
    # From https://api2.buddypunch.com/.well-known/oauth-protected-resource.
    # None of the server's tools uses the webhook scopes, and a webhook would
    # keep sending employee and time data out after a run ends.
    published = """
    employees:read employees:write punches:read punches:write locations:read
    locations:write departmentcodes:read departmentcodes:write positions:read
    positions:write payperiods:read payperiods:write timecards:read timecards:write
    groups:read groups:write geofences:read geofences:write pto:read pto:write
    webhooks:read webhooks:write timeentries:read timeentries:write shifts:read
    shifts:write compliancerules:read compliancerules:write
    """.split()
    left_out = {"webhooks:read", "webhooks:write"}
    entry = next((e for e in get_mcp_catalog() if e.name == "mcp_buddy_punch"), None)
    assert entry is not None, "mcp_buddy_punch is missing from the catalog"
    scopes = set(entry.mcp_server.oauth_scopes or [])
    assert scopes == (set(published) - left_out) | {"offline_access"}


@pytest.mark.parametrize(
    "name, scopes",
    [
        ("mcp_maintainx", ["mcp:read", "offline_access"]),
        ("mcp_tire_library", ["mcp:tools", "offline_access"]),
    ],
)
def test_sign_in_asks_to_stay_connected_when_only_the_sign_in_server_lists_it(
    name, scopes
):
    # Their resources list one scope and leave out offline_access, which only
    # the authorization server advertises.
    entry = next(e for e in get_mcp_catalog() if e.name == name)
    assert entry.mcp_server.oauth_scopes == scopes


def test_tire_library_is_reached_at_its_streamable_http_address():
    # The vendor's guide gives /sse, which answers only GET, the older SSE
    # transport. Our client POSTs, which the address without /sse accepts.
    entry = next(e for e in get_mcp_catalog() if e.name == "mcp_tire_library")
    assert entry.mcp_server.server_url == "https://mcp.tireweblibrary.com"


@pytest.mark.parametrize("name", ["mcp_projul", "mcp_trainual"])
def test_services_that_document_a_token_offer_sign_in_first(name):
    entry = next(e for e in get_mcp_catalog() if e.name == name)
    assert entry.mcp_server.auth_methods == ["oauth", "bearer"]


def test_basecamp_sign_in_requests_full_access_and_asks_to_stay_connected():
    # Its resource lists mcp, read and full, and only its authorization server
    # lists offline_access. The consent page lets the person pick read-only.
    entry = get_mcp_catalog_entry_for_url("https://mcp.basecamp.com/mcp")
    assert entry is not None and entry.name == "mcp_basecamp"
    assert entry.mcp_server.oauth_scopes == ["mcp", "read", "full", "offline_access"]


def test_lawcus_asks_which_region_hosts_the_firm():
    entry = next(e for e in get_mcp_catalog() if e.name == "mcp_lawcus")
    assert entry.mcp_server.connection_mode == "custom"
    assert [option.label for option in entry.mcp_server.server_url_options] == [
        "US",
        "EU",
    ]


def test_moz_local_offers_sign_in_before_its_api_key():
    entry = next(e for e in get_mcp_catalog() if e.name == "mcp_moz_local")
    assert entry.mcp_server.auth_methods == ["oauth", "bearer"]


def test_planning_center_requests_every_read_scope_and_no_write_scope():
    # From https://mcp.planningcenteronline.com/.well-known/oauth-protected-resource.
    published = """
    mcp:read mcp:write mcp:people:read mcp:services:read mcp:groups:read
    mcp:registrations:read mcp:check_ins:read mcp:calendar:read mcp:giving:read
    mcp:publishing:read mcp:people:write mcp:services:write
    """.split()
    entry = next(e for e in get_mcp_catalog() if e.name == "mcp_planning_center")
    scopes = entry.mcp_server.oauth_scopes or []
    assert sorted(scopes) == sorted(s for s in published if s.endswith(":read"))
    assert not entry.mcp_server.oauth_request_all_scopes


def test_fieldcamp_sign_in_leaves_out_only_the_opt_in_customer_inbox():
    # From https://mcp.fieldcamp.ai/.well-known/oauth-protected-resource.
    published = """
    clients:read clients:write jobs:read jobs:write requests:read requests:write
    estimates:read estimates:write invoices:read invoices:write products:read
    products:write calendar:read calendar:write team:read analytics:read inbox:read
    """.split()
    entry = next(e for e in get_mcp_catalog() if e.name == "mcp_fieldcamp")
    assert set(published) - set(entry.mcp_server.oauth_scopes or []) == {"inbox:read"}


def test_highlevel_sign_in_can_write_only_what_its_description_covers():
    entry = next(e for e in get_mcp_catalog() if e.name == "mcp_highlevel")
    writes = {
        scope
        for scope in entry.mcp_server.oauth_scopes or []
        if not scope.endswith(".readonly")
    }
    assert {re.split(r"[./]", scope)[0] for scope in writes} == {
        "blogs",
        "contacts",
        "conversations",
        "emails",
        "opportunities",
        "socialplanner",
    }


# Every tool each vendor's MCP tool reference listed on 2026-12-23. These
# servers can move money, message people or collect signatures, so dropping or
# misspelling a tool in our map fails here. A vendor's later rename does not.
DEEL_PUBLISHED_TOOLS = """
approveItOrder_beta archiveAsset assignWorkersToItHardwarePolicy
assignWorkersToItSeats ats_applications_create
ats_applications_interview_plan_create ats_applications_list ats_attachments_get
ats_candidates_create ats_candidates_list ats_interview_feedback_list
ats_jobs_create ats_jobs_list ats_offers_list cancelAClearanceRequest cancelItOrder
clearItAsset collectItAsset contract_amendment_create contract_amendment_list
contract_create contract_get contract_invoice_adjustment_list contract_list
contract_off_cycle_payment_create contract_off_cycle_payment_get
contract_off_cycle_payment_list contract_sign createAsset
createAtsAttachmentFile-v2026-01-01_beta createItOrder decideAClearanceRequest
declineItOrder_beta deliverItAsset document_compliance_download
document_compliance_list enrolAssetIntoAddon_beta eor_additional_cost_get
eor_benefit_list eor_contract_benefit_list eor_contract_form_get eor_contract_get
eor_employment_cost_batch eor_employment_cost_calculate eor_payslip_list
eor_start_date_get eor_validation_get eor_worker_create
external_org_personal_info_update get_people_me gp_payslip_list
hiring_insights_employment_comparison_list hiring_insights_eor_cost_calculate
hiring_insights_salary_calculate hiring_insights_summary_get
hiring_insights_take_home_pay_calculate immigration_client_case_get
immigration_document_get immigration_visa_requirement_get immigration_visa_type_list
invoice_adjustment_create invoice_adjustment_update invoice_deel_invoice_list
invoice_get invoice_list it_asset_get it_asset_list it_order_get it_order_list
it_policy_list listClearanceRequests listItAgreements listItPolicyUsers
listItProducts listItSeats listItWarehouses listJobInterviewPlanStages_beta
listRequestLogs_beta listTokenActivity_beta lookup_country_list lookup_currency_list
lookup_job_title_list lookup_list lookup_seniority_list lookup_timeoff_type_list
onboarding_tracker_hris_get onboarding_tracker_list org_custom_field_get
org_custom_field_list org_get org_hris_person_get org_legal_entity_list
org_person_custom_field_list org_person_list org_personal_info_update
org_structures_list org_team_list payment_breakdown_get reassignItAgreement
reports_detailed_payment_list retrieveAClearanceRequest retrieveAnItAgreement
retrieveAnItProduct retrieveAnItWarehouse retrievePaymentReceipts
retrieveRequestLog_beta retrieveRequestLogsSummary_beta retrieveTheItSeatContract
time_tracking_shift_external_get time_tracking_shift_list
time_tracking_shift_rate_external_get time_tracking_shift_rate_list
timeoff_dailies_list timeoff_entitlement_list timeoff_policy_list
timeoff_policy_validation_template_list timeoff_request_create
timeoff_request_delete timeoff_request_list timeoff_request_update transferItAsset
unarchiveAsset updateAssetLocation updateAsset_beta
""".split()

TAX1099_PUBLISHED_TOOLS = """
form1042sGetformdetails form1042sValidate form1095bGetformdetails form1095bValidate
form1095cGetformdetails form1095cValidate form1098Getformdetails form1098Validate
form1099bGetformdetails form1099bValidate form1099divGetformdetails
form1099divValidate form1099gGetformdetails form1099gValidate
form1099intGetformdetailsV1 form1099intGetformdetailsV2 form1099intValidate
form1099kGetformdetails form1099kValidate form1099miscGetformdetails
form1099miscValidate form1099necValidate form1099rGetformdetails form1099rValidate
formImportonly1042s formImportonly1095b formImportonly1095c formImportonly1098
formImportonly1099b formImportonly1099div formImportonly1099g formImportonly1099int
formImportonly1099k formImportonly1099misc formImportonly1099nec formImportonly1099r
formImportonlyEdit1042s formImportonlyEdit1095b formImportonlyEdit1095c
formImportonlyEdit1098 formImportonlyEdit1099b formImportonlyEdit1099div
formImportonlyEdit1099g formImportonlyEdit1099int formImportonlyEdit1099k
formImportonlyEdit1099misc formImportonlyEdit1099r getForm1099necGetformdetails
payerDelete payerGetbyclientids payerGetbyids payerSave payerValidate
paymentFormsImportSubmit1099misc paymentFormsImportSubmit1099nec pdfFormsGetpdfs
pdfFormsGetpdfssummary pdfGetpdfsW8w9 pdfSavepdfreconciliation
putFormImportonlyEdit1099nec recipientDelete recipientGetinfo recipientSave
recipientValidate
""".split()

GODADDY_PUBLISHED_TOOLS = """
add_store_collection_products add_store_product_media
add_store_product_to_collections add_store_variant_attribute_values
adjust_store_inventory archive_store_collection archive_store_product
archive_store_variant archive_store_variants cancel_checkout
check_domain_availability check_mailbox_eligibility commit_store_inventory
complete_checkout create_cart create_checkout create_mailbox create_store_collection
create_store_location create_store_product create_store_products
create_store_variant create_store_variant_price create_store_variants
enable_store_app get_cart get_checkout get_domain get_mailbox get_order get_product
get_store get_store_collection get_store_inventory_count get_store_location
get_store_order get_store_product get_store_variant list_domains list_mailboxes
list_store_app_enablements list_store_channels list_stores lookup_catalog
release_store_inventory remove_store_collection_products
remove_store_product_from_collections remove_store_product_media search_catalog
search_store_collections search_store_inventory_counts search_store_locations
search_store_orders search_store_products search_store_variants
stock_store_inventory suggest_domains update_cart update_checkout
update_store_collection update_store_product update_store_variant
update_store_variant_price
""".split()

LOOP_RETURNS_PUBLISHED_TOOLS = """
add-return-note-tool add-to-allowlist-tool add-to-blocklist-tool cancel-return-tool
close-return-tool flag-return-tool get-return-timeline-tool get-return-tool
get-shop-info-tool get-workflow-tool list-allowlist-tool list-blocklist-tool
list-fraud-categories-tool list-returns-tool list-skills-tool list-workflows-tool
load-skill-tool process-return-tool read-return-policies-tool reject-return-tool
remove-from-allowlist-tool remove-from-blocklist-tool report-fraud-tool
unflag-return-tool
""".split()

SYNCRO_PUBLISHED_TOOLS = """
add_estimate_line_item add_invoice_line_item add_ticket_comment add_timer_entry
attach_file_to_ticket charge_timer_entry convert_estimate_to_invoice create_alert
create_appointment create_asset create_contact create_customer create_estimate
create_invoice create_product create_ticket delete_po_line_item email_estimate
email_invoice get_alert get_appointment get_asset get_contact get_current_user
get_customer get_docs_article get_estimate get_invoice get_product get_ticket
get_ticket_comments list_alerts list_appointments list_assets list_contacts
list_customers list_estimates list_invoices list_invoices_by_amount
list_overdue_invoices list_products list_ticket_comments list_tickets
list_timeclock_entries list_users print_invoice print_ticket search search_docs
update_appointment update_asset update_contact update_customer update_estimate
update_estimate_line_item update_invoice update_po_line_item update_product
update_ticket update_timer_entry
""".split()

SHIPPO_PUBLISHED_TOOLS = """
shippo_describe_tool shippo_list_tools shippo_read_execute_tool
shippo_write_execute_tool
""".split()

IGNITION_PUBLISHED_TOOLS = """
add_client_group_member add_contact add_deal_note add_proposal_option
add_proposal_project add_proposal_service_group add_proposal_workflow
add_proposed_service archive_campaign_audience archive_client archive_client_group
archive_invoice archive_project_template archive_proposal assign_client_owners
assign_service_category attach_agreed_service_project_template
attach_proposal_document attach_proposed_service_project
bulk_attach_project_template bulk_create_projects_from_template
bulk_update_billing_group_schedule cancel_scheduled_proposal_send
check_client_group_member_removal compare_project_template_versions
copy_proposal_to_client create_campaign_audience create_change_order create_client
create_client_campaign create_client_group create_deal create_email_template
create_form_using_template create_invoice_draft
create_invoice_draft_from_billing_items create_invoice_draft_from_wip
create_message_template create_project_from_template create_project_template
create_proposal create_proposal_using_template create_service create_terms_template
create_work_comment create_work_project create_work_task delete_client_campaign
delete_work_comment describe_tool end_agreed_service get_billing_item
get_campaign_template get_category_tools get_change_order get_client
get_client_campaign get_client_group get_client_nps_summary get_compliance_request
get_deal get_form get_invoice get_payment get_practice_info get_project_template
get_proposal get_proposal_document get_proposal_summary get_proposal_work_preview
get_proposal_workflows get_service get_service_workflow get_tax_rate
get_terms_template get_time_breakdown get_time_entry get_time_report get_user
get_wip_performance get_wip_summary get_work_project get_work_task import_clients
increase_proposal_prices link_proposed_service_project list_agreed_services
list_ai_changes list_billing_items list_campaign_audience_filter_fields
list_campaign_audiences list_campaign_recipients list_campaign_templates
list_change_orders list_charge_out_rates list_client_campaigns
list_client_group_members list_client_groups list_client_nps_responses
list_client_payment_methods list_clients list_compliance_requests
list_custom_field_definitions list_deals list_document_templates
list_email_templates list_form_templates list_forms list_invoices
list_message_templates list_payments list_project_template_uses
list_project_templates list_proposal_history list_proposal_templates list_proposals
list_proposed_services list_service_categories list_services list_stages
list_tax_rates list_terms_placeholders list_terms_templates list_time_entries
list_tool_categories list_users list_wip_entries list_work_comments
list_work_projects list_work_tasks list_work_types list_xero_tracking_categories
lose_deal move_deal_to_stage move_proposal_to_draft move_proposed_service
preview_bulk_billing_group_schedule preview_bulk_project_template_attach
preview_campaign_audience preview_client_import preview_project_template_upgrade
preview_proposal_refresh reassign_work_tasks refresh_proposal
remove_client_group_member remove_proposal_document remove_proposal_option
remove_proposal_project remove_proposal_service_group remove_proposal_workflow
remove_proposed_service remove_proposed_service_project rename_campaign_audience
renew_proposal renew_proposals_bulk replace_proposed_service reschedule_work_tasks
restore_client restore_client_group save_charge_out_rate save_proposal_as_template
save_proposal_billing_group save_time_entry send_client_nps_survey
send_client_nps_survey_bulk send_document_for_signature send_form_to_client
send_invoice_to_client send_proposal_to_client set_proposal_signatories
share_proposal_link stop_time_entry submit_feedback transition_time_entry
undo_ai_changes update_campaign_template_text update_change_order_service
update_client update_client_campaign update_client_group update_contact
update_draft_proposals_bulk update_email_template update_message_template
update_project_template update_proposal update_proposal_project
update_proposal_template update_proposal_workflow_settings update_proposed_service
update_proposed_service_portion update_service update_service_aml_check
update_service_workflow update_terms_template update_work_comment
update_work_project update_work_task update_work_task_review_and_notify
upgrade_project_template_uses validate_proposal_document void_invoice win_deal
""".split()

ACTIVECAMPAIGN_PUBLISHED_TOOLS = """
active_intelligence_approve active_intelligence_cancel
active_intelligence_capabilities active_intelligence_get active_intelligence_respond
active_intelligence_start add_contact_to_automation add_contact_to_deal
add_contact_to_list add_field_to_field_group add_form_blocked_email_domains
add_tag_to_contact build_business_goal bulk_import_contacts bulk_import_status_list
cancel_automation_run cancel_campaign_run catalog_copy-a-score
catalog_create-a-score catalog_list-deal-stage-history
catalog_retrieve-default-account-owner catalog_retrieve-task-outcomes-setting
check_automation_can_edit check_contact_segment_match
check_contact_segment_match_by_external_id check_dkim_records
check_from_domain_authentication confirm_campaign_schedule confirm_campaign_send
copy_campaign create_account create_account_custom_field create_account_note
create_account_user create_address create_address_list create_brand_kit
create_business_goal create_calendar create_campaign create_campaign_message_link
create_connection create_contact create_contact_custom_field
create_contact_field_relationship create_contact_field_value create_contact_note
create_contact_tag create_conversion create_conversion_label
create_custom_instruction create_custom_object_schema_child create_deal
create_deal_custom_field create_deal_note create_deal_pipeline create_deal_role
create_deal_stage create_ecom_customer create_ecom_order create_event_name
create_field_group create_field_option create_field_options create_form
create_form_optin_email create_list create_list_group_permission create_message
create_message_variable create_note create_or_update_contact
create_private_custom_object_schema create_public_custom_object_schema
create_saved_response create_site_tracking_domain create_site_tracking_whitelisting
create_sms_brand_form create_sms_broadcast create_sms_campaign_form
create_sms_quiet_hours create_task create_task_outcome create_task_reminder
create_task_type create_task_type_outcome_assignment create_template
create_user_group create_webhook deal_owner_bulk_update describe_entity_type
draft_automation duplicate_campaign edit_automation edit_campaign
end_contact_automation explain_contact_segment_match
explain_contact_segment_match_by_external_id generate_automation generate_campaign
generate_dashboard_widget get_account get_account_contact get_account_custom_field
get_account_custom_field_value get_account_user get_account_user_by_email
get_account_user_by_username get_activecampaign_account_settings
get_activity_recipient_activity get_activity_recipient_contact
get_activity_recipient_record get_address get_address_group get_address_list
get_archived_contact get_automation get_automation_goal get_automation_goal_showcase
get_automation_goal_stats get_automation_history_entry get_automation_run_automation
get_automation_run_contact get_automation_run_end get_automation_sms_block
get_automation_sms_block_metrics get_automation_sms_snapshot get_brand_kit
get_brand_kit_creation get_brand_kit_tone get_brand_kit_website_history get_branding
get_bulk_import_status get_business_goal get_business_goal_with_assets get_calendar
get_campaign get_campaign_editor_markup get_campaign_email_clients
get_campaign_generation_context get_campaign_history get_campaign_links
get_campaign_message_source get_campaign_messages get_campaign_report_totals
get_campaign_send_status get_connection get_contact get_contact_activity
get_contact_automation get_contact_conversion get_contact_conversion_contact
get_contact_conversion_conversion get_contact_conversion_point
get_contact_conversion_point_contact get_contact_conversion_trigger
get_contact_custom_field get_contact_data get_contact_data_record get_contact_deal
get_contact_email get_contact_field_relationship get_contact_field_value
get_contact_field_values get_contact_import_log_row get_contact_list_memberships
get_contact_list_subscription get_contact_log get_contact_organization
get_contact_restore_request get_contact_score_values get_contact_social_data
get_contact_social_data_record get_contact_tag_assignment get_contact_tags
get_contact_trends get_content_manager_file get_content_manager_folder
get_conversion get_conversion_label get_conversion_metrics get_conversion_statistics
get_conversion_trends get_current_account_user get_custom_instruction
get_custom_object_record get_custom_object_record_by_external_id
get_custom_object_schema get_deal get_deal_custom_field get_deal_custom_field_value
get_deal_pipeline get_deal_stage get_default_brand_kit get_ecom_customer
get_ecom_customer_behavior_summary get_ecom_order get_ecom_order_product
get_ecom_order_status_summary get_ecom_revenue_summary get_event_tracking
get_field_group_member get_field_option get_form get_form_html get_geo_address
get_geo_ip get_geo_ip_address get_goal_completion get_goal_completion_automation
get_goal_completion_contact get_goal_completion_goal get_goal_completion_list_entry
get_goal_completion_list_entry_completion get_goal_completion_list_entry_list
get_goal_completion_run get_goal_completion_tag get_goal_completion_tag_completion
get_goal_completion_tag_tag get_list get_list_exclusion get_list_group_permission
get_message_variable get_note get_profile get_saved_response
get_saved_segment_summary get_score get_segment get_segment_at_timestamp
get_segment_match_all_result get_segment_match_some_result get_segment_metadata
get_site_tracking_code get_site_tracking_status get_sms_area_code get_sms_brand_form
get_sms_broadcast get_sms_broadcast_metrics get_sms_broadcast_snapshot
get_sms_broadcast_snapshot_by_ids get_sms_campaign_form get_sms_credits get_tag
get_task get_task_outcome get_task_type get_task_type_outcome_assignment
get_template get_top_contacts get_tracked_event get_tracked_event_contact
get_user_group get_webhook get_whatsapp_flow_execution
get_whatsapp_flow_execution_contact get_whatsapp_template_by_id
import_campaign_design is_phone_only_contacts_enabled link_contact_to_account
list_account_contacts list_account_custom_field_values list_account_custom_fields
list_account_users list_accounts list_activity_recipient_records list_address_groups
list_address_lists list_addresses list_all_custom_object_schemas
list_archived_contacts list_automation_blocks list_automation_build_options
list_automation_contact_runs list_automation_goals list_automation_history_entries
list_automation_run_goals list_automation_run_history list_automation_run_steps
list_automation_runs list_automation_sms_block_failures
list_automation_sms_block_recipients list_automation_sms_blocks
list_automation_triggers list_automations list_bounce_logs list_brand_kit
list_brand_kit_competitors list_brandings list_business_goals
list_business_goals_with_conversions list_calendars list_campaign_bounces
list_campaign_forwards list_campaign_message_totals list_campaign_opens
list_campaign_runs list_campaign_templates list_campaign_unopens
list_campaign_unsubscribes list_campaigns list_connections
list_contact_account_links list_contact_activities
list_contact_automation_entry_counts list_contact_automation_history
list_contact_automations list_contact_bounce_logs list_contact_conversion_activities
list_contact_conversion_attributions list_contact_conversion_point_attributions
list_contact_conversion_points list_contact_conversions list_contact_custom_fields
list_contact_data list_contact_deals list_contact_emails
list_contact_field_relationships list_contact_field_values list_contact_geo_ips
list_contact_goals list_contact_import_log_rows list_contact_list_subscriptions
list_contact_logs list_contact_notes list_contact_primary_deals
list_contact_restore_requests list_contact_secondary_deals list_contact_social_data
list_contact_tag_assignments list_contact_tracked_events list_contacts
list_content_manager_file_folders list_content_manager_file_keywords
list_content_manager_folder_files list_content_manager_folders
list_content_manager_keyword_files list_conversion_labels list_conversion_metrics
list_conversion_statistics list_conversions list_custom_object_schema_records
list_dashboard_widgets list_deal_activities list_deal_custom_field_values
list_deal_custom_fields list_deal_notes list_deal_pipelines list_deal_roles
list_deal_stages list_deals list_ecom_customers list_ecom_order_products
list_ecom_orders list_ecom_top_products list_email_activities list_entity_types
list_event_names list_field_group_members list_field_options list_forms
list_geo_addresses list_geo_ips list_goal_completion_list_entries
list_goal_completion_lists list_goal_completion_tags list_goal_completions
list_group_limits list_groups list_import_failed_rows list_import_history
list_inaccessible_deal_pipelines list_list_exclusions list_list_group_permissions
list_lists list_logs_for_contact list_message_variables list_messages list_notes
list_personalization_tags list_products_of_ecom_order
list_recent_automation_contacts list_recent_contact_activities list_saved_responses
list_saved_segment_summaries list_scores list_site_tracking_domains
list_site_tracking_whitelistings list_sms_area_codes list_sms_broadcast_failures
list_sms_broadcast_recipients list_sms_broadcasts list_sms_campaign_forms
list_sms_lists list_sms_quiet_hours list_standard_field_settings list_tags
list_tags_of_goal_completion list_task_outcomes list_task_reminders
list_task_type_outcome_assignments list_task_types list_tasks list_templates
list_tracked_events list_webhook_event_types list_webhooks
list_whatsapp_conversations list_whatsapp_flow_execution_contacts
list_whatsapp_flow_executions list_whatsapp_templates manage_campaign_template
move_deals_to_stage poll_automation_generation_status
poll_campaign_generation_status prepare_campaign_schedule prepare_campaign_send
preview_campaign_message redo_campaign_version remove_contact_from_automation
render_asset render_automation_widget render_automations_widget
render_campaign_widget render_campaigns_widget render_contacts_table_widget
render_contacts_widget render_lists_widget render_segment_widget render_tags_widget
restore_campaign_version run_campaign_performance_report save_campaign_as_template
save_drafted_automation search_content_manager_files send_whatsapp_template_message
set_account_custom_field_value set_campaign_audience set_deal_custom_field_value
start_brand_kit_creation start_segment_match_all
start_segment_match_all_from_definition start_segment_match_some translate_segment
unschedule_campaign update_campaign update_campaign_message update_contact
update_contact_field_value update_deal update_deal_note update_deal_pipeline
update_deal_stage update_list
""".split()

ALBI_PUBLISHED_TOOLS = """
compare_estimate_to_invoice create_contact create_note create_organization
create_project create_relationship_activity create_task delete_note
delete_relationship_activity delete_task get_company_details get_company_vocabulary
get_current_user get_dry_log get_estimates_and_orders get_latest_ai_report
get_my_notifications get_project_close_blockers get_project_communications
get_project_details get_project_email get_project_equipment get_project_financials
get_project_signatures get_project_status_history get_project_timeline
get_project_timeline_item get_relationship_activity get_user_workload list_companies
list_contacts list_credits list_equipment list_expenses list_invoices
list_organization_projects list_organizations list_payments list_project_files
list_project_links list_project_relationships list_project_staff list_projects
list_relationship_activities list_staff list_tasks lookup_external_id preview_write
run_dry_log_checks search update_project_dates update_project_equipment
update_project_staff update_task
""".split()

# From https://mcp.monid.ai/v1's tools/list after sign-in (server 2.6.3), since
# Monid's docs publish no tool names. monid_run reaches every endpoint Monid
# sells, including ones that send texts and email, mail letters, buy phone
# numbers and pay.
MONID_PUBLISHED_TOOLS = """
monid_balance monid_discover monid_dispute monid_feedback monid_get_resource
monid_get_resource_external monid_get_run monid_inspect monid_list_resource_events
monid_list_resources monid_list_runs monid_list_workspaces monid_promo_codes
monid_redeem_promo_code monid_release_resource monid_run monid_stop_run monid_topup
""".split()

# From https://getdial.ai/mcp's tools/list after sign-in on 2026-12-29. Dial texts and
# calls real people and buys phone numbers.
DIAL_PUBLISHED_TOOLS = """
add_group_participants add_policy_entries create_group create_policy create_webhook
delete_policy delete_webhook demote_group_participants get_account_status get_call
get_location get_policy get_webhook get_webhook_secret list_calls list_contacts
list_group_participants list_groups list_locations list_messages list_numbers
list_policies list_webhooks lookup_number ping_webhook place_call
promote_group_participants purchase_number remove_group_participants
remove_policy_entries reply_to_message request_location send_message
set_number_properties start_typing stop_call stop_typing update_message update_policy
update_webhook wait_for_event
""".split()

# From https://www.cashfree.com/docs/tools-ai/mcp-server, the hosted server's list,
# on 2027-01-01. Its write tools create live orders, payment links and offers.
CASHFREE_PUBLISHED_TOOLS = """
cancel_payment_link create_offer create_order create_payment_link download_report
fetch_payment_link_details generate_recon_report generate_summary_report
get_business_performance_trends get_customer_insights get_eligible_payment_methods
get_instant_settlement_rates get_merchant_free_trial_credits get_merchant_pg_config
get_next_settlement_date get_on_demand_charges get_on_demand_daily_limit
get_on_demand_eligible_funds get_on_demand_settlement_activation_status get_order
get_order_extended get_orders_for_a_payment_link get_payment_by_id get_payment_modes
get_payment_performance get_payments_for_an_order get_refund get_report_status
get_settlement_recon_routes get_settlement_summary get_standard_settlement_details
get_transaction_details get_unsettled_amount get_vendor_settlement_details
list_reports report_feedback search_disputes search_offers
search_on_demand_settlements search_orders search_payment_links search_product_docs
search_refunds search_standard_settlements search_transactions
search_vendor_settlements
""".split()

# From https://apidocs.shiprocket.in/guides/mcp/, the hosted connector's list, on
# 2027-01-01. Assigning a courier charges the seller's wallet.
SHIPROCKET_PUBLISHED_TOOLS = """
cancel_order create_order generate_shipment_label list_pickup_addresses order_detail
order_exchange order_list order_track return_order schedule_pickup ship_order
shipping_rate_calculator
""".split()

# The AvaTax tools of https://developer.avalara.com/mcp-servers/avatax/, with the
# prefix Avalara's MCP page gives gateway tools ("avatax__calculate_tax"), on
# 2027-01-01. Other products' prefixes aren't published.
AVALARA_GATEWAY_PUBLISHED_TOOLS = """
avatax__calculate_tax avatax__create_nexus avatax__get_companies avatax__get_nexus
avatax__get_nexus_definitions avatax__get_tax_code_definitions
avatax__get_tax_code_recommendations avatax__get_transaction avatax__get_transactions
avatax__refund_transaction avatax__validate_address avatax__void_transaction
""".split()

# The tools https://www.handoff.ai/setup.md names, on 2027-01-01.
HANDOFF_PUBLISHED_TOOLS = """
create_construction_estimate create_project get_estimate update_project
""".split()


@pytest.mark.parametrize(
    "name, published",
    [
        ("mcp_monid", MONID_PUBLISHED_TOOLS),
        ("mcp_deel", DEEL_PUBLISHED_TOOLS),
        ("mcp_dial", DIAL_PUBLISHED_TOOLS),
        ("mcp_tax1099", TAX1099_PUBLISHED_TOOLS),
        ("mcp_godaddy", GODADDY_PUBLISHED_TOOLS),
        ("mcp_loop_returns", LOOP_RETURNS_PUBLISHED_TOOLS),
        ("mcp_syncro", SYNCRO_PUBLISHED_TOOLS),
        ("mcp_shippo", SHIPPO_PUBLISHED_TOOLS),
        ("mcp_ignition", IGNITION_PUBLISHED_TOOLS),
        ("mcp_activecampaign", ACTIVECAMPAIGN_PUBLISHED_TOOLS),
        ("mcp_albi", ALBI_PUBLISHED_TOOLS),
        ("mcp_cashfree", CASHFREE_PUBLISHED_TOOLS),
        ("mcp_shiprocket", SHIPROCKET_PUBLISHED_TOOLS),
        ("mcp_avalara", AVALARA_GATEWAY_PUBLISHED_TOOLS),
        ("mcp_handoff", HANDOFF_PUBLISHED_TOOLS),
    ],
)
def test_high_stakes_effect_maps_name_exactly_the_published_tools(name, published):
    effects = get_mcp_effect_maps()[name]
    mapped = effects.read + effects.external + effects.irreversible
    assert sorted(mapped) == sorted(published)


SMALL_BUSINESS_SERVERS = [
    "mcp_7shifts",
    "mcp_activecampaign",
    "mcp_albi",
    "mcp_avalara",
    "mcp_avalara_avatax",
    "mcp_avalara_exemption_certificates",
    "mcp_bigcommerce",
    "mcp_basecamp",
    "mcp_billy",
    "mcp_buddy_punch",
    "mcp_bsport",
    "mcp_buffer",
    "mcp_cal_com",
    "mcp_cashfree",
    "mcp_cisco_meraki",
    "mcp_databox",
    "mcp_deel",
    "mcp_detrack",
    "mcp_dext",
    "mcp_dial",
    "mcp_drata",
    "mcp_efax",
    "mcp_ergo_next",
    "mcp_dsers",
    "mcp_duda",
    "mcp_egnyte",
    "mcp_dubsado",
    "mcp_evernote",
    "mcp_fathom_finance",
    "mcp_fieldcamp",
    "mcp_fleetx",
    "mcp_flexport",
    "mcp_follow_up_boss",
    "mcp_found",
    "mcp_givebutter",
    "mcp_godaddy",
    "mcp_gorilladesk",
    "mcp_greenhouse",
    "mcp_gorgias",
    "mcp_handoff",
    "mcp_harvest",
    "mcp_highergov",
    "mcp_helium_10",
    "mcp_highlevel",
    "mcp_honeybook",
    "mcp_hospitable",
    "mcp_ignition",
    "mcp_imanage",
    "mcp_jibble",
    "mcp_jobtread",
    "mcp_jotform",
    "mcp_katana",
    "mcp_kit",
    "mcp_lawnpro",
    "mcp_lili",
    "mcp_limble",
    "mcp_lofty",
    "mcp_loop_returns",
    "mcp_magicplan",
    "mcp_mailchimp",
    "mcp_maintainx",
    "mcp_marginedge",
    "mcp_meta_ads",
    "mcp_minut",
    "mcp_ottimate",
    "mcp_moz_local",
    "mcp_msg91",
    "mcp_pandadoc",
    "mcp_pipedrive",
    "mcp_planning_center",
    "mcp_projul",
    "mcp_properly",
    "mcp_productive",
    "mcp_proposify",
    "mcp_quo",
    "mcp_quoteiq",
    "mcp_recharge",
    "mcp_qwilr",
    "mcp_recruit_crm",
    "mcp_salarybox",
    "mcp_samsara",
    "mcp_scalepad",
    "mcp_seekout",
    "mcp_servicem8",
    "mcp_sellerboard",
    "mcp_shippo",
    "mcp_shiprocket",
    "mcp_slack",
    "mcp_smartsheet",
    "mcp_spectora",
    "mcp_stack",
    "mcp_stax",
    "mcp_syncro",
    "mcp_synder",
    "mcp_tabs",
    "mcp_tax1099",
    "mcp_teamviewer",
    "mcp_tiktok_ads",
    "mcp_tire_library",
    "mcp_trainual",
    "mcp_togal_ai",
    "mcp_trello",
    "mcp_tutorcruncher",
    "mcp_vanta",
    "mcp_wheelhouse",
    "mcp_whitespark",
    "mcp_wisk",
    "mcp_wrike",
    "mcp_zeffy",
    "mcp_zoominfo",
]
# These publish no tool names, but their vendors document that nothing on the
# server can create, change or delete data.
DOCUMENTED_READ_ONLY_SERVERS = {
    "mcp_dubsado",
    "mcp_minut",
    "mcp_ottimate",
    "mcp_properly",
    "mcp_salarybox",
    "mcp_wisk",
}
SMALL_BUSINESS_EFFECT_MAPS = [
    name for name in SMALL_BUSINESS_SERVERS if name not in DOCUMENTED_READ_ONLY_SERVERS
]
RISKY_WORDS = {
    "approve",
    "bulk",
    "cancel",
    "charge",
    "delete",
    "email",
    "invite",
    "pay",
    "publish",
    "refund",
    "restore",
    "send",
    "sign",
    "submit",
    "unlock",
    "void",
}
READ_WORDS = {
    "calculate",
    "check",
    "count",
    "download",
    "fetch",
    "find",
    "get",
    "list",
    "lookup",
    "preview",
    "query",
    "read",
    "retrieve",
    "search",
    "view",
}
# Tools whose names sound risky but that, by the vendor's description, only
# compute or check, edit templates, settings or drafts, bring back an archived
# record or an earlier version, change records in bulk without notifying anyone,
# report feedback to the vendor, start, stop or test the vendor's own assistant
# on a draft or preview, or only prepare a change that another tool applies.
RISKY_SOUNDING_SAFE_TOOLS = {
    ("mcp_7shifts", "send-feedback"),
    ("mcp_activecampaign", "add_form_blocked_email_domains"),
    ("mcp_activecampaign", "bulk_import_status_list"),
    ("mcp_activecampaign", "create_form_optin_email"),
    ("mcp_activecampaign", "deal_owner_bulk_update"),
    ("mcp_activecampaign", "prepare_campaign_send"),
    ("mcp_activecampaign", "restore_campaign_version"),
    ("mcp_cal_com", "create_cal_event_phone_invite_link"),
    ("mcp_deel", "hiring_insights_take_home_pay_calculate"),
    ("mcp_dext", "submit_feedback"),
    ("mcp_dsers", "create_pre_publish_products"),
    ("mcp_dsers", "update_pre_publish_product_content"),
    ("mcp_dsers", "update_pre_publish_product_organization"),
    ("mcp_dsers", "update_pre_publish_product_price"),
    ("mcp_duda", "conversation_cancel"),
    ("mcp_duda", "conversation_send_message"),
    ("mcp_duda", "marketing_create_email_tmpl"),
    ("mcp_duda", "marketing_email_recipe"),
    ("mcp_duda", "marketing_email_tmpl_library"),
    ("mcp_duda", "marketing_find_email_tmpls"),
    ("mcp_duda", "marketing_update_email_tmpl"),
    ("mcp_duda", "restore_aeo_prompts"),
    ("mcp_evernote", "restore_note"),
    ("mcp_follow_up_boss", "bulk_update_people"),
    ("mcp_follow_up_boss", "review_delete_record"),
    ("mcp_follow_up_boss", "submit_fub_feedback"),
    ("mcp_gorgias", "cancel_simulation_run"),
    ("mcp_gorgias", "create_support_email_integration"),
    ("mcp_gorgias", "restore_gaia_skill_version"),
    ("mcp_gorgias", "restore_macros"),
    ("mcp_gorgias", "sign_in_ai_agent_preview_shopper"),
    ("mcp_gorgias", "submit_feature_request"),
    ("mcp_ignition", "bulk_attach_project_template"),
    ("mcp_ignition", "bulk_create_projects_from_template"),
    ("mcp_ignition", "bulk_update_billing_group_schedule"),
    ("mcp_ignition", "create_email_template"),
    ("mcp_ignition", "renew_proposals_bulk"),
    ("mcp_ignition", "restore_client"),
    ("mcp_ignition", "restore_client_group"),
    ("mcp_ignition", "save_charge_out_rate"),
    ("mcp_ignition", "update_draft_proposals_bulk"),
    ("mcp_ignition", "update_email_template"),
    ("mcp_jotform", "create_sign_document"),
    ("mcp_jotform", "send_feedback"),
    ("mcp_kit", "bulk_create_custom_fields"),
    ("mcp_kit", "bulk_create_subscribers"),
    ("mcp_kit", "bulk_create_tags"),
    ("mcp_kit", "bulk_update_subscriber_custom_field_values"),
    ("mcp_quoteiq", "automations_email_templates_list"),
    ("mcp_sellerboard", "bulk_job_add_rows"),
    ("mcp_sellerboard", "bulk_job_create"),
    ("mcp_sellerboard", "bulk_job_list"),
    ("mcp_sellerboard", "bulk_job_status"),
    ("mcp_slack", "slack_send_message_draft"),
    ("mcp_stax", "Terminal-void-or-refund-routing"),
}


def tool_name_words(tool: str) -> list[str]:
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", tool)
    return [word.lower() for word in re.split(r"[_\-.]+", spaced) if word]


@pytest.mark.parametrize("name", SMALL_BUSINESS_EFFECT_MAPS)
def test_tools_named_for_sends_payments_and_deletes_are_irreversible(name):
    effects = get_mcp_effect_maps()[name]
    vendor_prefix = name.removeprefix("mcp_").split("_")[0]
    unguarded = []
    for tool in effects.read + effects.external:
        words = tool_name_words(tool)
        if words and words[0] == vendor_prefix:
            words = words[1:]
        if not words or words[0] in READ_WORDS:
            continue
        if RISKY_WORDS & set(words) and (name, tool) not in RISKY_SOUNDING_SAFE_TOOLS:
            unguarded.append(tool)
    assert unguarded == []


@pytest.mark.parametrize("name", SMALL_BUSINESS_SERVERS)
def test_every_small_business_server_has_an_effect_map_or_is_read_only(name):
    assert name in {entry.name for entry in get_mcp_catalog()}
    effects = get_mcp_effect_maps().get(name)
    names_tools = bool(
        effects and (effects.read or effects.external or effects.irreversible)
    )
    assert names_tools != (name in DOCUMENTED_READ_ONLY_SERVERS)


@pytest.mark.parametrize(
    "name",
    [
        "mcp_basecamp",
        "mcp_bsport",
        "mcp_buddy_punch",
        "mcp_dext",
        "mcp_egnyte",
        "mcp_fieldcamp",
        "mcp_greenhouse",
        "mcp_jibble",
        "mcp_magicplan",
        "mcp_maintainx",
        "mcp_moz_local",
        "mcp_projul",
        "mcp_qwilr",
        "mcp_recharge",
        "mcp_recruit_crm",
        "mcp_servicem8",
        "mcp_stack",
        "mcp_synder",
        "mcp_trainual",
        "mcp_vanta",
        "mcp_wheelhouse",
        "mcp_zeffy",
    ],
)
def test_a_write_dropped_from_a_map_built_on_a_copied_listing_still_pauses(name):
    # These names come from copies of the vendors' listings, so any may be out
    # of date. A tool the map doesn't name is judged by its name alone.
    effects = get_mcp_effect_maps()[name]
    for tool in effects.external + effects.irreversible:
        assert looks_like_write(tool), tool
    server = next(e for e in get_mcp_catalog() if e.name == name).mcp_server
    # A server with an address for each region is found by any of them.
    url = server.server_url or server.server_url_options[0].url
    assert needs_review("send_renamed_tool", catalog_server=True, server_url=url)
    assert not needs_review("get_renamed_tool", catalog_server=True, server_url=url)


@pytest.mark.parametrize(
    "name, tool", [("mcp_cloudflare", "execute"), ("mcp_jobtread", "query")]
)
def test_a_catch_all_tool_that_reads_and_writes_is_external(name, tool):
    # As read, its writes would run unchecked even with the approval gate on; as
    # irreversible, every read would count as permanent
    # (docs/engineering/hosted-mcp-catalog.md).
    assert get_mcp_effect_maps()[name].effect_of(tool) == "external"


@pytest.mark.parametrize("tool", ["vibe_edit_rows", "vibe_edit_tables"])
def test_duda_vibe_edits_that_can_delete_ask_first(tool):
    # Duda's reference says they insert, update and delete.
    server = next(e for e in get_mcp_catalog() if e.name == "mcp_duda").mcp_server
    for option in server.server_url_options:
        assert mcp_tool_effect(option.url, tool) == "irreversible"
        assert needs_review(tool, catalog_server=True, server_url=option.url)


def test_no_catalogued_server_is_limited_to_read_access():
    for entry in get_mcp_catalog():
        server = entry.mcp_server
        assert not server.oauth_write_scopes, entry.name
        assert "readonly" not in (server.server_url or ""), entry.name


def test_a_connection_saved_against_an_old_address_still_finds_its_server():
    entry = get_mcp_catalog_entry_for_url("https://api.githubcopilot.com/mcp/readonly")
    assert entry is not None and entry.name == "mcp_github"
    assert "legacy_server_urls" not in entry.mcp_server.model_dump()


@pytest.mark.parametrize(
    "url",
    [
        "http://vendor.com/mcp",
        "https://localhost/mcp",
        "https://127.0.0.1/mcp",
        "https://192.168.1.1/mcp",
        "https://service.internal/mcp",
        "https://user:secret@vendor.com/mcp",
        "https://vendor.com/mcp?api_key=secret",
        "https://vendor.com/mcp#secret",
        "https://vendor.com:8443/mcp",
        "https://vendor.com/ mc p",
    ],
)
@pytest.mark.parametrize("field", ["server_url", "documentation_url"])
def test_catalog_rejects_unsafe_urls(url: str, field: str):
    data = get_mcp_catalog()[0].mcp_server.model_dump()
    data[field] = url
    with pytest.raises(ValidationError):
        MCPServerMetadata.model_validate(data)


@pytest.mark.parametrize(
    "changes",
    [
        {"server_url": None},
        {"connection_mode": "custom"},
        {"server_url": None, "connection_mode": "custom", "allow_custom_url": True},
    ],
)
def test_catalog_rejects_misleading_connection_modes(
    changes: dict[str, str | bool | None],
):
    data = get_mcp_catalog()[0].mcp_server.model_dump()
    data.update(changes)
    with pytest.raises(ValidationError):
        MCPServerMetadata.model_validate(data)


def test_custom_presets_require_authentication_methods():
    data = get_mcp_catalog()[0].mcp_server.model_dump()
    data.update(server_url=None, connection_mode="custom")
    data.pop("auth_methods")
    with pytest.raises(ValidationError, match="auth_methods"):
        MCPServerMetadata.model_validate(data)


def test_catalog_rejects_duplicate_names():
    entry = get_mcp_catalog()[0].model_dump()
    with pytest.raises(ValueError, match="unique"):
        parse_mcp_catalog(json.dumps([entry, entry]))


def oauth_server_data():
    return {
        "server_url": "https://mcp.vendor.com/mcp",
        "documentation_url": "https://docs.vendor.com/mcp",
        "setup_instructions": "Sign in to the vendor.",
        "connection_mode": "hosted",
        "auth_methods": ["oauth"],
    }


@pytest.mark.parametrize(
    "changes",
    [
        {"auth_methods": []},
        {"auth_methods": ["oauth", "oauth"]},
        {"server_url": None, "connection_mode": "custom", "auth_methods": []},
        {"auth_methods": ["bearer"], "oauth_scopes": []},
    ],
)
def test_catalog_rejects_inconsistent_authentication(changes):
    with pytest.raises(ValidationError):
        MCPServerMetadata.model_validate({**oauth_server_data(), **changes})


def test_requesting_every_advertised_scope_is_an_oauth_setting():
    data = {**oauth_server_data(), "oauth_request_all_scopes": True}
    assert MCPServerMetadata.model_validate(data).oauth_request_all_scopes
    with pytest.raises(ValidationError, match="require OAuth"):
        MCPServerMetadata.model_validate({**data, "auth_methods": ["bearer"]})
    with pytest.raises(ValidationError, match="not both"):
        MCPServerMetadata.model_validate({**data, "oauth_scopes": ["read"]})


@pytest.mark.parametrize("field", ["oauth_scopes", "oauth_write_scopes"])
@pytest.mark.parametrize(
    "scopes",
    [[""], ["read write"], ["read\twrite"], ["read\x00write"], ["read", "read"]],
)
def test_catalog_rejects_invalid_scope_tokens(field, scopes):
    data = {**oauth_server_data(), "oauth_scopes": []}
    data[field] = scopes
    with pytest.raises(ValidationError):
        MCPServerMetadata.model_validate(data)


def test_catalog_rejects_overlapping_scope_profiles():
    with pytest.raises(ValidationError):
        MCPServerMetadata.model_validate(
            {
                **oauth_server_data(),
                "oauth_scopes": ["read"],
                "oauth_write_scopes": ["read", "write"],
            }
        )


def test_catalog_preserves_empty_and_vendor_specific_scope_profiles():
    server = MCPServerMetadata.model_validate(
        {
            **oauth_server_data(),
            "oauth_scopes": [],
            "oauth_write_scopes": [
                "project:documents.write",
                "https://api.vendor.com/scope",
            ],
        }
    )
    assert server.oauth_scopes == []
    assert server.oauth_write_scopes == [
        "project:documents.write",
        "https://api.vendor.com/scope",
    ]


def catalog_entry(name, server):
    return MCPCatalogEntry.model_validate(
        {
            "name": name,
            "display_name": name,
            "description": "Vendor tools.",
            "mcp_server": server,
        }
    )


@pytest.mark.parametrize(
    "url,matched",
    [
        ("https://mcp.vendor.com/mcp", True),
        ("https://MCP.VENDOR.COM:443/mcp/", True),
        ("https://mcp.vendor.com/oauth", True),
        ("https://eu.vendor.com/mcp", True),
        ("https://mcp.vendor.com/other", False),
        ("https://mcp.vendor.com.evil.com/mcp", False),
        ("https://mcp.vendor.com@evil.com/mcp", False),
        ("https://user@mcp.vendor.com/mcp", False),
        ("https://mcp.vendor.com/mcp?tenant=other", False),
        ("https://mcp.vendor.com/mcp#other", False),
        ("http://mcp.vendor.com/mcp", False),
        ("https://mcp.vendor.com:8443/mcp", False),
    ],
)
def test_catalog_matches_only_complete_known_urls(url, matched):
    entry = catalog_entry(
        "mcp_vendor",
        {
            **oauth_server_data(),
            "oauth_server_url": "https://mcp.vendor.com/oauth",
            "server_url_options": [{"label": "EU", "url": "https://eu.vendor.com/mcp"}],
        },
    )
    with patch(
        "backend.integrations.mcp_catalog.get_mcp_catalog", return_value=(entry,)
    ):
        result = get_mcp_catalog_entry_for_url(url)

    assert result == (entry if matched else None)


def test_effect_maps_load_for_catalogued_servers_only():
    maps = get_mcp_effect_maps()
    assert {"mcp_github", "mcp_stripe", "mcp_atlassian"} <= set(maps)
    with pytest.raises(ValueError, match="not in the catalog"):
        parse_mcp_effect_maps(json.dumps({"mcp_nowhere": {"source": "x"}}))


def test_a_tool_cannot_carry_two_effects():
    with pytest.raises(ValidationError, match="more than one"):
        parse_mcp_effect_maps(
            json.dumps(
                {"mcp_github": {"source": "x", "read": ["t"], "irreversible": ["t"]}}
            )
        )


@pytest.mark.parametrize(
    "url, tool, effect",
    [
        ("https://api.githubcopilot.com/mcp/", "issue_read", "read"),
        ("https://api.githubcopilot.com/mcp/", "create_branch", "external"),
        ("https://api.githubcopilot.com/mcp/", "issue_write", "irreversible"),
        (
            "https://api.githubcopilot.com/mcp/",
            "merge_pull_request",
            "irreversible",
        ),
        ("https://api.githubcopilot.com/mcp/", "not_published", None),
        ("https://mcp.cloudflare.com/mcp", "search", "read"),
        ("https://mcp.cloudflare.com/mcp", "docs", "read"),
        ("https://mcp.cloudflare.com/mcp", "whoami", "read"),
        ("https://mcp.cloudflare.com/mcp", "execute", "external"),
        ("https://mcp.supabase.com/mcp", "list_tables", "read"),
        ("https://mcp.supabase.com/mcp", "execute_sql", "external"),
        ("https://mcp.supabase.com/mcp", "merge_branch", "irreversible"),
        ("https://mcp.ramp.com/mcp", "ramp_get_transactions", "read"),
        ("https://mcp.ramp.com/mcp", "ramp_edit_transaction", "external"),
        ("https://mcp.ramp.com/mcp", "ramp_pay_with_x402", "irreversible"),
        ("https://mcp.ramp.com/mcp", "ramp_issue_one_off_funds", "irreversible"),
        ("https://mcp.ramp.com/mcp", "ramp_approve_or_reject_bill", "irreversible"),
        ("https://mcp.ramp.com/mcp", "ramp_redeem_statement_credit", "irreversible"),
        ("https://mcp.mercury.com/mcp", "listTransactions", "read"),
        ("https://mcp.mercury.com/mcp", "updateTransaction", "external"),
        ("https://mcp.mercury.com/mcp", "requestSendMoney", "irreversible"),
        ("https://mcp.mercury.com/mcp", "approveReimbursement", "irreversible"),
        ("https://mcp.mercury.com/mcp", "cancelReimbursement", "irreversible"),
        ("https://mcp.mercury.com/mcp", "not_published", None),
        ("https://mcp.clickup.com/mcp", "clickup_get_task", "read"),
        ("https://mcp.clickup.com/mcp", "clickup_update_task", "external"),
        ("https://mcp.clickup.com/mcp", "clickup_send_chat_message", "irreversible"),
        ("https://mcp.clickup.com/mcp", "clickup_delete_task", "irreversible"),
        ("https://mcp.clickup.com/mcp", "not_published", None),
        ("https://mcp.mixpanel.com/mcp", "Run-Query", "read"),
        ("https://mcp-eu.mixpanel.com/mcp", "Update-Dashboard", "external"),
        ("https://mcp-in.mixpanel.com/mcp", "Delete-Cohort", "irreversible"),
        ("https://mcp.mixpanel.com/mcp", "Merge-Group", "irreversible"),
        ("https://mcp.mixpanel.com/mcp", "not_published", None),
        ("https://mcp.datadoghq.com/v1/mcp", "search_datadog_logs", "read"),
        ("https://mcp.datadoghq.eu/v1/mcp", "update_datadog_monitor", None),
        ("https://mcp.ap1.datadoghq.com/v1/mcp", "create_datadog_monitor", "external"),
        (
            "https://mcp.us5.datadoghq.com/v1/mcp",
            "delete_datadog_dashboard",
            "irreversible",
        ),
        ("https://mcp.netlify.com/mcp", "netlify-deploy-services-reader", "read"),
        ("https://mcp.netlify.com/mcp", "netlify-deploy-services-updater", "external"),
        (
            "https://netlify-mcp.netlify.app/mcp",
            "netlify-project-manage-env-vars",
            "irreversible",
        ),
        ("https://mcp.netlify.com/mcp", "not_published", None),
        ("https://mcp.launchdarkly.com/mcp", "get-flags", "read"),
        ("https://mcp.launchdarkly.com/mcp", "toggle-flag", "external"),
        ("https://mcp.launchdarkly.com/mcp", "delete-flag", "irreversible"),
        ("https://mcp.launchdarkly.com/mcp", "not_published", None),
        ("https://getdial.ai/mcp", "list_messages", "read"),
        ("https://getdial.ai/mcp", "start_typing", "external"),
        ("https://getdial.ai/mcp", "place_call", "irreversible"),
        ("https://getdial.ai/mcp", "not_published", None),
        ("https://mcp.monid.ai/v1", "monid_discover", "read"),
        ("https://mcp.monid.ai/v1", "monid_topup", "external"),
        ("https://mcp.monid.ai/v1", "monid_run", "irreversible"),
        ("https://mcp.monid.ai/v1", "monid_release_resource", "irreversible"),
        ("https://mcp.monid.ai/v1", "not_published", None),
        ("https://mcp.example.com/mcp", "get_things", None),
    ],
)
def test_a_tool_takes_its_effect_from_its_servers_map(url, tool, effect):
    assert mcp_tool_effect(url, tool) == effect


@pytest.mark.parametrize(
    "name, tool",
    [
        # A catch-all is classed by the worst call it can make: this one can buy
        # a paid plan and change live prices, so reads through it ask too.
        ("mcp_wheelhouse", "execute"),
        # Giving someone their sign-in back grants access, alone or in bulk.
        ("mcp_greenhouse", "activate_user"),
        ("mcp_greenhouse", "bulk_activate_users"),
    ],
)
def test_tools_that_can_charge_money_or_grant_access_are_irreversible(name, tool):
    assert get_mcp_effect_maps()[name].effect_of(tool) == "irreversible"
