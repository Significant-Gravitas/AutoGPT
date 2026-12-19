import json
from unittest.mock import patch

import pytest
from pydantic import ValidationError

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


# Every tool the server listed on 2026-11-12. The billed ones charge the user's
# AI/ML API balance, so the effect map must make each of them ask first.
AIMLAPI_FREE_TOOLS = [
    "account_balance",
    "account_usage",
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
    "embeddings_create",
    "image_generate",
    "jev_model_search",
    "jev_tool_search",
    "llm_chat",
    "tools_run",
    "video_generate",
]


@pytest.mark.parametrize("tool", AIMLAPI_BILLED_TOOLS)
def test_aimlapi_billed_tools_are_never_mapped_as_reads(tool: str):
    assert mcp_tool_effect("https://mcp.aimlapi.com/mcp", tool) == "external"


@pytest.mark.parametrize("tool", AIMLAPI_FREE_TOOLS)
def test_aimlapi_free_tools_are_mapped_as_reads(tool: str):
    assert mcp_tool_effect("https://mcp.aimlapi.com/mcp", tool) == "read"


def test_aimlapi_effect_map_names_exactly_the_published_tools():
    effects = get_mcp_effect_maps()["mcp_aimlapi"]
    assert sorted(effects.read) == AIMLAPI_FREE_TOOLS
    assert sorted(effects.external) == AIMLAPI_BILLED_TOOLS
    assert effects.irreversible == []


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
        ("https://mcp.example.com/mcp", "get_things", None),
    ],
)
def test_a_tool_takes_its_effect_from_its_servers_map(url, tool, effect):
    assert mcp_tool_effect(url, tool) == effect
