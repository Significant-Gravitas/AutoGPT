"""Curated sender-domain catalogs for supported integrations and roadmap demand.

Two strictly disjoint static catalogs:
1. ``SUPPORTED_TOOL_CATALOG`` maps sender domains to AutoGPT's native providers
   (``ProviderName`` / block providers) and official hosted MCP catalog servers
   (``mcp_catalog.json``).
2. ``UNSUPPORTED_SAAS_CATALOG`` maps sender domains to popular SaaS tools that
   AutoGPT does not yet integrate. Only canonical slugs from this static
   allowlist are ever recorded for roadmap prioritization — unknown, personal,
   or company domains are discarded without logging.
"""

import functools
from typing import TypeVar

from publicsuffixlist import PublicSuffixList
from pydantic.dataclasses import dataclass

_EntryT = TypeVar("_EntryT", "SupportedToolEntry", "UnsupportedToolEntry")


@dataclass(frozen=True)
class SupportedToolEntry:
    slug: str
    display_name: str
    domains: tuple[str, ...]
    category: str
    native_provider: str | None = None
    mcp_name: str | None = None
    # High-volume notification senders get their own dedicated inbox search slot
    # so they cannot crowd out quieter tools inside a shared OR bucket.
    dedicated_query: bool = False
    # The vendor also mails people who have no account with it, such as a
    # shop's buyers or a job's applicants, so most of its mail says nothing
    # about who uses the tool.
    mails_outsiders: bool = False


@dataclass(frozen=True)
class UnsupportedToolEntry:
    slug: str
    display_name: str
    domains: tuple[str, ...]
    category: str


def _server(
    name: str,
    display_name: str,
    domains: tuple[str, ...],
    category: str,
    *,
    dedicated_query: bool = False,
    mails_outsiders: bool = False,
) -> SupportedToolEntry:
    """A tool connected only through the MCP catalog's server *name*."""
    return SupportedToolEntry(
        slug=name,
        display_name=display_name,
        domains=domains,
        category=category,
        mcp_name=name,
        dedicated_query=dedicated_query,
        mails_outsiders=mails_outsiders,
    )


_mails_outsiders = functools.partial(_server, mails_outsiders=True)

# Servers whose vendors also mail people outside their own accounts.
_SERVERS_THAT_MAIL_OUTSIDERS: tuple[SupportedToolEntry, ...] = (
    # Shops, shipping and bookings: a buyer, or a guest.
    _mails_outsiders(
        "mcp_shiprocket", "Shiprocket", ("shiprocket.in", "shiprocket.com"), "shipping"
    ),
    _mails_outsiders(
        "mcp_shippo", "Shippo", ("goshippo.com", "shippo.com"), "shipping"
    ),
    _mails_outsiders("mcp_detrack", "Detrack", ("detrack.com",), "shipping"),
    _mails_outsiders("mcp_loop_returns", "Loop", ("loopreturns.com",), "ecommerce"),
    _mails_outsiders(
        "mcp_recharge",
        "Recharge",
        ("rechargeapps.com", "rechargepayments.com", "getrecharge.com"),
        "ecommerce",
    ),
    _mails_outsiders("mcp_gorgias", "Gorgias", ("gorgias.com",), "support"),
    _mails_outsiders("mcp_katana", "Katana", ("katanamrp.com",), "operations"),
    _mails_outsiders("mcp_cal_com", "Cal.com", ("cal.com",), "scheduling"),
    _mails_outsiders("mcp_hospitable", "Hospitable", ("hospitable.com",), "property"),
    _mails_outsiders("mcp_wisk", "WISK", ("wisk.ai",), "operations"),
    # Money: whoever is billed or paid.
    _mails_outsiders("mcp_cashfree", "Cashfree", ("cashfree.com",), "payments"),
    _mails_outsiders("mcp_stax", "Stax", ("staxpayments.com",), "payments"),
    _mails_outsiders("mcp_tabs", "Tabs", ("tabs.com",), "finance"),
    _mails_outsiders("mcp_found", "Found", ("found.com",), "finance"),
    _mails_outsiders("mcp_lili", "Lili", ("lili.co",), "finance"),
    _mails_outsiders("mcp_mercury", "Mercury", ("mercury.com",), "finance"),
    _mails_outsiders("mcp_ramp", "Ramp", ("ramp.com",), "finance"),
    _mails_outsiders("mcp_ottimate", "Ottimate", ("ottimate.com",), "finance"),
    _mails_outsiders("mcp_avalara", "Avalara", ("avalara.com",), "finance"),
    # Proposals, jobs and files: the client they are sent to.
    _mails_outsiders("mcp_proposify", "Proposify", ("proposify.com",), "sales"),
    _mails_outsiders("mcp_qwilr", "Qwilr", ("qwilr.com",), "sales"),
    _mails_outsiders("mcp_ignition", "Ignition", ("ignitionapp.com",), "sales"),
    _mails_outsiders(
        "mcp_productive", "Productive", ("productive.io",), "project_management"
    ),
    _mails_outsiders(
        "mcp_harvest",
        "Harvest",
        ("harvestapp.com", "getharvest.com"),
        "project_management",
    ),
    _mails_outsiders("mcp_lofty", "Lofty", ("lofty.com",), "crm"),
    _mails_outsiders("mcp_servicem8", "ServiceM8", ("servicem8.com",), "field_service"),
    _mails_outsiders("mcp_quoteiq", "QuoteIQ", ("myquoteiq.com",), "field_service"),
    _mails_outsiders("mcp_handoff", "Handoff", ("handoff.ai",), "field_service"),
    _mails_outsiders("mcp_albi", "Albi", ("albiware.com",), "field_service"),
    _mails_outsiders("mcp_stack", "STACK", ("stackct.com",), "field_service"),
    # Requests, forms and messages: whoever sent or got one.
    _mails_outsiders("mcp_msg91", "MSG91", ("msg91.com",), "communication"),
    _mails_outsiders("mcp_efax", "eFax", ("efax.com",), "communication"),
    _mails_outsiders(
        "mcp_jotform", "Jotform", ("jotform.com",), "forms", dedicated_query=True
    ),
    _mails_outsiders(
        "mcp_maintainx",
        "MaintainX",
        ("maintainx.com", "getmaintainx.com"),
        "operations",
    ),
    _mails_outsiders("mcp_limble", "Limble", ("limblecmms.com",), "operations"),
    _mails_outsiders("mcp_cisco_meraki", "Meraki", ("meraki.com",), "infra"),
    # People looked up or hired: the person themselves.
    _mails_outsiders("mcp_greenhouse", "Greenhouse", ("greenhouse.io",), "recruiting"),
    _mails_outsiders(
        "mcp_recruit_crm", "Recruit CRM", ("recruitcrm.io",), "recruiting"
    ),
    _mails_outsiders("mcp_zoominfo", "ZoomInfo", ("zoominfo.com",), "sales"),
)

# Supported AutoGPT integrations: native connectable providers + official MCP catalog.
SUPPORTED_TOOL_CATALOG: tuple[SupportedToolEntry, ...] = (
    # --- High-volume core work tools (dedicated query slots) ---
    SupportedToolEntry(
        slug="github",
        display_name="GitHub",
        domains=("github.com",),
        category="dev",
        native_provider="github",
        mcp_name="mcp_github",
        dedicated_query=True,
    ),
    SupportedToolEntry(
        slug="linear",
        display_name="Linear",
        domains=("linear.app",),
        category="project_management",
        native_provider="linear",
        mcp_name="mcp_linear",
        dedicated_query=True,
    ),
    SupportedToolEntry(
        slug="slack",
        display_name="Slack",
        domains=("slack.com",),
        category="communication",
        native_provider="slack",
        mcp_name="mcp_slack",
        dedicated_query=True,
    ),
    SupportedToolEntry(
        slug="notion",
        display_name="Notion",
        domains=("makenotion.com", "notion.so"),
        category="docs",
        native_provider="notion",
        mcp_name="mcp_notion",
        dedicated_query=True,
    ),
    SupportedToolEntry(
        slug="stripe",
        display_name="Stripe",
        domains=("stripe.com",),
        category="payments",
        native_provider="stripe",
        mcp_name="mcp_stripe",
        dedicated_query=True,
    ),
    SupportedToolEntry(
        slug="hubspot",
        display_name="HubSpot",
        domains=("hubspot.com", "hubspotemail.net"),
        category="crm",
        native_provider="hubspot",
        mcp_name="mcp_hubspot",
        dedicated_query=True,
    ),
    SupportedToolEntry(
        slug="discord",
        display_name="Discord",
        domains=("discord.com", "discordapp.com"),
        category="communication",
        native_provider="discord",
        dedicated_query=True,
    ),
    SupportedToolEntry(
        slug="zendesk",
        display_name="Zendesk",
        # Ticket mail comes from each account's own subdomain, like
        # support@acme.zendesk.com, and an agent can get a lot of it.
        domains=("zendesk.com",),
        category="support",
        native_provider="zendesk",
        dedicated_query=True,
    ),
    SupportedToolEntry(
        slug="mcp_atlassian",
        display_name="Atlassian (Jira / Confluence)",
        domains=("atlassian.com", "atlassian.net"),
        category="project_management",
        mcp_name="mcp_atlassian",
        dedicated_query=True,
    ),
    SupportedToolEntry(
        slug="mcp_posthog",
        display_name="PostHog",
        domains=("posthog.com",),
        category="analytics",
        mcp_name="mcp_posthog",
        dedicated_query=True,
    ),
    SupportedToolEntry(
        slug="mcp_sentry",
        display_name="Sentry",
        # Sentry's notifications come from md.getsentry.com.
        domains=("sentry.io", "getsentry.com"),
        category="observability",
        mcp_name="mcp_sentry",
        dedicated_query=True,
    ),
    SupportedToolEntry(
        slug="mcp_supabase",
        display_name="Supabase",
        domains=("supabase.com", "supabase.io"),
        category="infra",
        mcp_name="mcp_supabase",
        dedicated_query=True,
    ),
    SupportedToolEntry(
        slug="mcp_cloudflare",
        display_name="Cloudflare",
        domains=("cloudflare.com",),
        category="infra",
        mcp_name="mcp_cloudflare",
        dedicated_query=True,
    ),
    SupportedToolEntry(
        slug="mcp_intercom",
        display_name="Intercom",
        domains=("intercom.io", "intercom.com"),
        category="support",
        mcp_name="mcp_intercom",
        dedicated_query=True,
    ),
    SupportedToolEntry(
        slug="mcp_calendly",
        display_name="Calendly",
        domains=("calendly.com",),
        category="scheduling",
        mcp_name="mcp_calendly",
        dedicated_query=True,
    ),
    # --- Native providers (bucketed) ---
    SupportedToolEntry(
        slug="airtable",
        display_name="Airtable",
        domains=("airtable.com",),
        category="database",
        native_provider="airtable",
        mcp_name="mcp_airtable",
    ),
    SupportedToolEntry(
        slug="apollo",
        display_name="Apollo.io",
        domains=("apollo.io",),
        category="sales",
        native_provider="apollo",
        mcp_name="mcp_apollo_io",
    ),
    SupportedToolEntry(
        slug="asana",
        display_name="Asana",
        domains=("asana.com",),
        category="project_management",
        native_provider="asana",
        mcp_name="mcp_asana",
    ),
    SupportedToolEntry(
        slug="quickbooks",
        display_name="QuickBooks",
        domains=("intuit.com", "quickbooks.com"),
        category="finance",
        native_provider="quickbooks",
    ),
    SupportedToolEntry(
        slug="todoist",
        display_name="Todoist",
        domains=("todoist.com",),
        category="project_management",
        native_provider="todoist",
        mcp_name="mcp_todoist",
    ),
    SupportedToolEntry(
        slug="twitter",
        display_name="X (Twitter)",
        domains=("x.com", "twitter.com"),
        category="social",
        native_provider="twitter",
    ),
    SupportedToolEntry(
        slug="reddit",
        display_name="Reddit",
        domains=("reddit.com", "redditmail.com"),
        category="social",
        native_provider="reddit",
    ),
    SupportedToolEntry(
        slug="medium",
        display_name="Medium",
        domains=("medium.com",),
        category="content",
        native_provider="medium",
    ),
    SupportedToolEntry(
        slug="wordpress",
        display_name="WordPress",
        domains=("wordpress.com",),
        category="cms",
        native_provider="wordpress",
    ),
    SupportedToolEntry(
        slug="telegram",
        display_name="Telegram",
        domains=("telegram.org",),
        category="communication",
        native_provider="telegram",
    ),
    SupportedToolEntry(
        slug="openai",
        display_name="OpenAI",
        domains=("openai.com",),
        category="ai",
        native_provider="openai",
    ),
    SupportedToolEntry(
        slug="anthropic",
        display_name="Anthropic",
        domains=("anthropic.com", "claude.ai"),
        category="ai",
        native_provider="anthropic",
    ),
    SupportedToolEntry(
        slug="elevenlabs",
        display_name="ElevenLabs",
        domains=("elevenlabs.io",),
        category="ai",
        native_provider="elevenlabs",
    ),
    SupportedToolEntry(
        slug="fal",
        display_name="fal.ai",
        domains=("fal.ai",),
        category="ai",
        native_provider="fal",
    ),
    SupportedToolEntry(
        slug="replicate",
        display_name="Replicate",
        domains=("replicate.com",),
        category="ai",
        native_provider="replicate",
    ),
    SupportedToolEntry(
        slug="open_router",
        display_name="OpenRouter",
        domains=("openrouter.ai",),
        category="ai",
        native_provider="open_router",
    ),
    SupportedToolEntry(
        slug="groq",
        display_name="Groq",
        domains=("groq.com",),
        category="ai",
        native_provider="groq",
    ),
    SupportedToolEntry(
        slug="pinecone",
        display_name="Pinecone",
        domains=("pinecone.io",),
        category="database",
        native_provider="pinecone",
    ),
    SupportedToolEntry(
        slug="e2b",
        display_name="E2B",
        domains=("e2b.dev",),
        category="infra",
        native_provider="e2b",
    ),
    SupportedToolEntry(
        slug="firecrawl",
        display_name="Firecrawl",
        domains=("firecrawl.dev",),
        category="data",
        native_provider="firecrawl",
    ),
    SupportedToolEntry(
        slug="exa",
        display_name="Exa",
        domains=("exa.ai",),
        category="data",
        native_provider="exa",
    ),
    SupportedToolEntry(
        slug="tavily",
        display_name="Tavily",
        domains=("tavily.com",),
        category="data",
        native_provider="tavily",
        mcp_name="mcp_tavily",
    ),
    SupportedToolEntry(
        slug="jina",
        display_name="Jina AI",
        domains=("jina.ai",),
        category="ai",
        native_provider="jina",
    ),
    SupportedToolEntry(
        slug="smartlead",
        display_name="Smartlead",
        domains=("smartlead.ai",),
        category="sales",
        native_provider="smartlead",
    ),
    SupportedToolEntry(
        slug="zerobounce",
        display_name="ZeroBounce",
        domains=("zerobounce.net",),
        category="sales",
        native_provider="zerobounce",
    ),
    SupportedToolEntry(
        slug="agent_mail",
        display_name="AgentMail",
        domains=("agentmail.to",),
        category="communication",
        native_provider="agent_mail",
        mcp_name="mcp_agentmail",
    ),
    SupportedToolEntry(
        slug="v0",
        display_name="v0",
        domains=("v0.dev",),
        category="ai",
        native_provider="v0",
    ),
    SupportedToolEntry(
        slug="ideogram",
        display_name="Ideogram",
        domains=("ideogram.ai",),
        category="ai",
        native_provider="ideogram",
    ),
    SupportedToolEntry(
        slug="ayrshare",
        display_name="Ayrshare",
        domains=("ayrshare.com",),
        category="social",
        native_provider="ayrshare",
    ),
    SupportedToolEntry(
        slug="bannerbear",
        display_name="Bannerbear",
        domains=("bannerbear.com",),
        category="design",
        native_provider="bannerbear",
    ),
    SupportedToolEntry(
        slug="mem0",
        display_name="Mem0",
        domains=("mem0.ai",),
        category="ai",
        native_provider="mem0",
    ),
    SupportedToolEntry(
        slug="allquiet",
        display_name="All Quiet",
        domains=("allquiet.app",),
        category="observability",
        native_provider="allquiet",
    ),
    SupportedToolEntry(
        slug="dataforseo",
        display_name="DataForSEO",
        domains=("dataforseo.com",),
        category="seo",
        native_provider="dataforseo",
    ),
    SupportedToolEntry(
        slug="aiml_api",
        display_name="AI/ML API",
        domains=("aimlapi.com",),
        category="ai",
        native_provider="aiml_api",
        mcp_name="mcp_aimlapi",
    ),
    SupportedToolEntry(
        slug="anysearch",
        display_name="AnySearch",
        domains=("anysearch.com",),
        category="data",
        native_provider="anysearch",
        mcp_name="mcp_anysearch",
    ),
    SupportedToolEntry(
        slug="parallel",
        display_name="Parallel",
        domains=("parallel.ai",),
        category="data",
        native_provider="parallel",
        mcp_name="mcp_parallel",
    ),
    SupportedToolEntry(
        slug="treg",
        display_name="Treg",
        domains=("treg.to",),
        category="automation",
        native_provider="treg",
        mcp_name="mcp_treg",
    ),
    SupportedToolEntry(
        slug="xero",
        display_name="Xero",
        # Xero sends its users' invoices to their customers from post.xero.com.
        domains=("xero.com",),
        category="finance",
        native_provider="xero",
        mcp_name="mcp_xero",
        dedicated_query=True,
        mails_outsiders=True,
    ),
    # --- Hosted MCP catalog integrations (bucketed) ---
    SupportedToolEntry(
        slug="mcp_monday",
        display_name="monday.com",
        domains=("monday.com",),
        category="project_management",
        mcp_name="mcp_monday",
    ),
    SupportedToolEntry(
        slug="mcp_canva",
        display_name="Canva",
        domains=("canva.com",),
        category="design",
        mcp_name="mcp_canva",
    ),
    SupportedToolEntry(
        slug="mcp_miro",
        display_name="Miro",
        domains=("miro.com",),
        category="design",
        mcp_name="mcp_miro",
    ),
    SupportedToolEntry(
        slug="mcp_zapier",
        display_name="Zapier",
        domains=("zapier.com",),
        category="automation",
        mcp_name="mcp_zapier",
    ),
    SupportedToolEntry(
        slug="mcp_brex",
        display_name="Brex",
        domains=("brex.com",),
        category="finance",
        mcp_name="mcp_brex",
    ),
    SupportedToolEntry(
        slug="mcp_paypal",
        display_name="PayPal",
        domains=("paypal.com",),
        category="payments",
        mcp_name="mcp_paypal",
    ),
    SupportedToolEntry(
        slug="mcp_klaviyo",
        display_name="Klaviyo",
        domains=("klaviyo.com",),
        category="marketing",
        mcp_name="mcp_klaviyo",
    ),
    SupportedToolEntry(
        slug="mcp_brevo",
        display_name="Brevo",
        domains=("brevo.com", "sendinblue.com"),
        category="marketing",
        mcp_name="mcp_brevo",
    ),
    SupportedToolEntry(
        slug="mcp_customer_io",
        display_name="Customer.io",
        domains=("customer.io",),
        category="marketing",
        mcp_name="mcp_customer_io",
    ),
    SupportedToolEntry(
        slug="mcp_attio",
        display_name="Attio",
        domains=("attio.com",),
        category="crm",
        mcp_name="mcp_attio",
    ),
    SupportedToolEntry(
        slug="mcp_clay",
        display_name="Clay",
        domains=("clay.com",),
        category="sales",
        mcp_name="mcp_clay",
    ),
    SupportedToolEntry(
        slug="mcp_gong",
        display_name="Gong",
        domains=("gong.io",),
        category="sales",
        mcp_name="mcp_gong",
    ),
    SupportedToolEntry(
        slug="mcp_fireflies",
        display_name="Fireflies.ai",
        domains=("fireflies.ai",),
        category="meetings",
        mcp_name="mcp_fireflies",
    ),
    SupportedToolEntry(
        slug="mcp_granola",
        display_name="Granola",
        domains=("granola.ai", "granola.so"),
        category="meetings",
        mcp_name="mcp_granola",
    ),
    SupportedToolEntry(
        slug="mcp_amplitude",
        display_name="Amplitude",
        domains=("amplitude.com",),
        category="analytics",
        mcp_name="mcp_amplitude",
    ),
    SupportedToolEntry(
        slug="mcp_langfuse",
        display_name="Langfuse",
        domains=("langfuse.com",),
        category="observability",
        mcp_name="mcp_langfuse",
    ),
    SupportedToolEntry(
        slug="mcp_neon",
        display_name="Neon",
        domains=("neon.tech",),
        category="database",
        mcp_name="mcp_neon",
    ),
    SupportedToolEntry(
        slug="mcp_webflow",
        display_name="Webflow",
        domains=("webflow.com",),
        category="cms",
        mcp_name="mcp_webflow",
    ),
    SupportedToolEntry(
        slug="mcp_wix",
        display_name="Wix",
        domains=("wix.com",),
        category="cms",
        mcp_name="mcp_wix",
    ),
    SupportedToolEntry(
        slug="mcp_coda",
        display_name="Coda",
        domains=("coda.io",),
        category="docs",
        mcp_name="mcp_coda",
    ),
    SupportedToolEntry(
        slug="mcp_chargebee",
        display_name="Chargebee",
        domains=("chargebee.com",),
        category="payments",
        mcp_name="mcp_chargebee",
    ),
    SupportedToolEntry(
        slug="mcp_plain",
        display_name="Plain",
        domains=("plain.com",),
        category="support",
        mcp_name="mcp_plain",
    ),
    SupportedToolEntry(
        slug="mcp_algolia_productivity",
        display_name="Algolia",
        domains=("algolia.com",),
        category="search",
        mcp_name="mcp_algolia_productivity",
    ),
    SupportedToolEntry(
        slug="mcp_apify",
        display_name="Apify",
        domains=("apify.com",),
        category="data",
        mcp_name="mcp_apify",
    ),
    SupportedToolEntry(
        slug="mcp_appwrite",
        display_name="Appwrite",
        domains=("appwrite.io",),
        category="infra",
        mcp_name="mcp_appwrite",
    ),
    SupportedToolEntry(
        slug="mcp_composio",
        display_name="Composio",
        domains=("composio.dev",),
        category="automation",
        mcp_name="mcp_composio",
    ),
    SupportedToolEntry(
        slug="mcp_craft",
        display_name="Craft",
        domains=("craft.do",),
        category="docs",
        mcp_name="mcp_craft",
    ),
    SupportedToolEntry(
        slug="mcp_sourcegraph",
        display_name="Sourcegraph",
        domains=("sourcegraph.com",),
        category="dev",
        mcp_name="mcp_sourcegraph",
    ),
    SupportedToolEntry(
        slug="mcp_amplemarket",
        display_name="Amplemarket",
        domains=("amplemarket.com",),
        category="sales",
        mcp_name="mcp_amplemarket",
    ),
    SupportedToolEntry(
        slug="mcp_bird",
        display_name="Bird",
        domains=("bird.com", "messagebird.com"),
        category="communication",
        mcp_name="mcp_bird",
    ),
    _server(
        "mcp_clickup",
        "ClickUp",
        ("clickup.com",),
        "project_management",
        dedicated_query=True,
    ),
    _server(
        "mcp_trello",
        "Trello",
        ("trello.com",),
        "project_management",
        dedicated_query=True,
    ),
    _server(
        "mcp_basecamp",
        "Basecamp",
        ("basecamp.com",),
        "project_management",
        dedicated_query=True,
    ),
    _server("mcp_wrike", "Wrike", ("wrike.com",), "project_management"),
    _server("mcp_evernote", "Evernote", ("evernote.com",), "docs"),
    _server("mcp_trainual", "Trainual", ("trainual.com",), "docs"),
    _server("mcp_ando", "Ando", ("ando.so",), "communication"),
    _server(
        "mcp_quo",
        "Quo",
        ("quo.com", "openphone.com"),
        "communication",
        dedicated_query=True,
    ),
    _server("mcp_dial", "Dial", ("getdial.ai",), "communication"),
    _server("mcp_pipedrive", "Pipedrive", ("pipedrive.com",), "crm"),
    _server("mcp_highlevel", "HighLevel", ("gohighlevel.com",), "crm"),
    _server("mcp_follow_up_boss", "Follow Up Boss", ("followupboss.com",), "crm"),
    _server("mcp_companyenrich", "CompanyEnrich", ("companyenrich.com",), "sales"),
    _server("mcp_crustdata", "Crustdata", ("crustdata.com",), "sales"),
    _server("mcp_gojiberry_ai", "Gojiberry", ("gojiberry.ai",), "sales"),
    _server("mcp_harmonic", "Harmonic", ("harmonic.ai",), "sales"),
    _server("mcp_highergov", "HigherGov", ("highergov.com",), "sales"),
    _server("mcp_monid", "Monid", ("monid.ai",), "data"),
    _server("mcp_superme", "SuperMe", ("superme.ai",), "sales"),
    _server("mcp_seekout", "SeekOut", ("seekout.com", "seekout.io"), "recruiting"),
    _server("mcp_mailchimp", "Mailchimp", ("mailchimp.com",), "marketing"),
    _server(
        "mcp_activecampaign", "ActiveCampaign", ("activecampaign.com",), "marketing"
    ),
    _server("mcp_kit", "Kit", ("kit.com", "convertkit.com"), "marketing"),
    _server("mcp_buffer", "Buffer", ("buffer.com",), "social"),
    _server("mcp_openseo", "OpenSEO", ("openseo.so",), "seo"),
    _server("mcp_whitespark", "Whitespark", ("whitespark.ca",), "seo"),
    _server("mcp_databox", "Databox", ("databox.com",), "analytics"),
    _server("mcp_higgsfield", "Higgsfield", ("higgsfield.ai",), "ai"),
    _server("mcp_mobbin", "Mobbin", ("mobbin.com",), "design"),
    _server("mcp_wonder", "Wonder", ("wonder.so",), "design"),
    _server("mcp_bigcommerce", "BigCommerce", ("bigcommerce.com",), "ecommerce"),
    _server("mcp_dsers", "DSers", ("dsers.com",), "ecommerce"),
    _server("mcp_helium_10", "Helium 10", ("helium10.com",), "ecommerce"),
    _server("mcp_godaddy", "GoDaddy", ("godaddy.com",), "infra"),
    _server("mcp_netlify", "Netlify", ("netlify.com",), "infra"),
    _server("mcp_depot", "Depot", ("depot.dev",), "dev"),
    _server("mcp_launchdarkly", "LaunchDarkly", ("launchdarkly.com",), "dev"),
    _server("mcp_opsera", "Opsera", ("opsera.io", "opsera.ai"), "dev"),
    _server("mcp_antimetal", "Antimetal", ("antimetal.com",), "observability"),
    _server("mcp_atlan", "Atlan", ("atlan.com",), "data"),
    _server("mcp_context_dev", "Context.dev", ("context.dev",), "data"),
    _server("mcp_dext", "Dext", ("dext.com",), "finance"),
    _server("mcp_fathom_finance", "Fathom", ("fathomhq.com",), "finance"),
    _server("mcp_marginedge", "MarginEdge", ("marginedge.com",), "finance"),
    _server("mcp_synder", "Synder", ("synder.com",), "finance"),
    _server("mcp_flexport", "Flexport", ("flexport.com",), "shipping"),
    _server("mcp_fleetx", "Fleetx", ("fleetx.io", "fleetx.ai"), "operations"),
    _server("mcp_magicplan", "magicplan", ("magicplan.app",), "field_service"),
    _server("mcp_togal_ai", "Togal.AI", ("togal.ai",), "field_service"),
    _server("mcp_tire_library", "Tire Library", ("tireweb.com",), "operations"),
    _server("mcp_minut", "Minut", ("minut.com",), "property"),
    _server("mcp_wheelhouse", "Wheelhouse", ("usewheelhouse.com",), "property"),
    _server("mcp_scalepad", "ScalePad", ("scalepad.com",), "operations"),
    _server("mcp_teamviewer", "TeamViewer", ("teamviewer.com",), "operations"),
    *_SERVERS_THAT_MAIL_OUTSIDERS,
)

# Static allowlist of popular SaaS tools nobody can connect to AutoGPT in one
# step: ones it doesn't integrate, and MCP servers at each customer's own address.
# Used strictly for aggregate PostHog roadmap demand measurement — never matched
# to arbitrary/unknown/personal domains.
UNSUPPORTED_SAAS_CATALOG: tuple[UnsupportedToolEntry, ...] = (
    # Cloud & Hosting
    UnsupportedToolEntry("vercel", "Vercel", ("vercel.com",), "infra"),
    UnsupportedToolEntry("aws", "AWS", ("amazonaws.com", "aws.amazon.com"), "infra"),
    UnsupportedToolEntry("render", "Render", ("render.com",), "infra"),
    UnsupportedToolEntry("railway", "Railway", ("railway.app", "railway.com"), "infra"),
    UnsupportedToolEntry("fly_io", "Fly.io", ("fly.io",), "infra"),
    UnsupportedToolEntry("heroku", "Heroku", ("heroku.com",), "infra"),
    UnsupportedToolEntry(
        "digitalocean", "DigitalOcean", ("digitalocean.com",), "infra"
    ),
    UnsupportedToolEntry("docker", "Docker", ("docker.com",), "infra"),
    UnsupportedToolEntry("hashicorp", "HashiCorp", ("hashicorp.com",), "infra"),
    UnsupportedToolEntry("tailscale", "Tailscale", ("tailscale.com",), "infra"),
    UnsupportedToolEntry("upstash", "Upstash", ("upstash.com",), "infra"),
    UnsupportedToolEntry("mongodb", "MongoDB", ("mongodb.com",), "database"),
    UnsupportedToolEntry(
        "planetscale", "PlanetScale", ("planetscale.com",), "database"
    ),
    UnsupportedToolEntry(
        "redis_cloud", "Redis Cloud", ("redis.com", "redis.io"), "database"
    ),
    UnsupportedToolEntry("elastic", "Elastic", ("elastic.co",), "database"),
    UnsupportedToolEntry("snowflake", "Snowflake", ("snowflake.com",), "data"),
    UnsupportedToolEntry("databricks", "Databricks", ("databricks.com",), "data"),
    UnsupportedToolEntry("dbt", "dbt", ("getdbt.com", "dbtlabs.com"), "data"),
    UnsupportedToolEntry("fivetran", "Fivetran", ("fivetran.com",), "data"),
    UnsupportedToolEntry("metabase", "Metabase", ("metabase.com",), "analytics"),
    UnsupportedToolEntry("hex", "Hex", ("hex.tech",), "analytics"),
    # Dev & CI/CD
    UnsupportedToolEntry("gitlab", "GitLab", ("gitlab.com",), "dev"),
    UnsupportedToolEntry("bitbucket", "Bitbucket", ("bitbucket.org",), "dev"),
    UnsupportedToolEntry("circleci", "CircleCI", ("circleci.com",), "dev"),
    UnsupportedToolEntry("npmjs", "npm", ("npmjs.com",), "dev"),
    UnsupportedToolEntry("snyk", "Snyk", ("snyk.io",), "security"),
    UnsupportedToolEntry("browserstack", "BrowserStack", ("browserstack.com",), "dev"),
    UnsupportedToolEntry("chromatic", "Chromatic", ("chromatic.com",), "dev"),
    UnsupportedToolEntry("cursor", "Cursor", ("cursor.sh", "cursor.com"), "ai_dev"),
    UnsupportedToolEntry("replit", "Replit", ("replit.com",), "ai_dev"),
    UnsupportedToolEntry("lovable", "Lovable", ("lovable.dev",), "ai_dev"),
    UnsupportedToolEntry("huggingface", "Hugging Face", ("huggingface.co",), "ai_dev"),
    UnsupportedToolEntry(
        "weights_and_biases", "Weights & Biases", ("wandb.ai",), "ai_dev"
    ),
    UnsupportedToolEntry("modal", "Modal", ("modal.com",), "ai_dev"),
    UnsupportedToolEntry("perplexity", "Perplexity", ("perplexity.ai",), "ai"),
    UnsupportedToolEntry("mistral", "Mistral AI", ("mistral.ai",), "ai"),
    UnsupportedToolEntry("deepgram", "Deepgram", ("deepgram.com",), "ai"),
    UnsupportedToolEntry("assemblyai", "AssemblyAI", ("assemblyai.com",), "ai"),
    UnsupportedToolEntry("midjourney", "Midjourney", ("midjourney.com",), "ai"),
    UnsupportedToolEntry("runway", "Runway", ("runwayml.com",), "ai"),
    # Observability, Incident & Feature Flags
    UnsupportedToolEntry("datadog", "Datadog", ("datadoghq.com",), "observability"),
    UnsupportedToolEntry("pagerduty", "PagerDuty", ("pagerduty.com",), "observability"),
    UnsupportedToolEntry("grafana", "Grafana", ("grafana.com",), "observability"),
    UnsupportedToolEntry("new_relic", "New Relic", ("newrelic.com",), "observability"),
    UnsupportedToolEntry("honeycomb", "Honeycomb", ("honeycomb.io",), "observability"),
    UnsupportedToolEntry(
        "betterstack", "Better Stack", ("betterstack.com",), "observability"
    ),
    UnsupportedToolEntry(
        "incident_io", "incident.io", ("incident.io",), "observability"
    ),
    UnsupportedToolEntry("rootly", "Rootly", ("rootly.com",), "observability"),
    UnsupportedToolEntry("checkly", "Checkly", ("checklyhq.com",), "observability"),
    UnsupportedToolEntry("statsig", "Statsig", ("statsig.com",), "analytics"),
    UnsupportedToolEntry("mixpanel", "Mixpanel", ("mixpanel.com",), "analytics"),
    UnsupportedToolEntry("segment", "Segment", ("segment.com",), "analytics"),
    UnsupportedToolEntry("fullstory", "FullStory", ("fullstory.com",), "analytics"),
    UnsupportedToolEntry("hotjar", "Hotjar", ("hotjar.com",), "analytics"),
    # Security & Auth
    UnsupportedToolEntry("okta", "Okta", ("okta.com",), "security"),
    UnsupportedToolEntry("auth0", "Auth0", ("auth0.com",), "security"),
    UnsupportedToolEntry("clerk", "Clerk", ("clerk.com", "clerk.dev"), "security"),
    UnsupportedToolEntry("workos", "WorkOS", ("workos.com",), "security"),
    UnsupportedToolEntry("1password", "1Password", ("1password.com",), "security"),
    UnsupportedToolEntry("vanta", "Vanta", ("vanta.com",), "security"),
    UnsupportedToolEntry("drata", "Drata", ("drata.com",), "security"),
    # Project Management & Docs
    UnsupportedToolEntry(
        "shortcut", "Shortcut", ("shortcut.com",), "project_management"
    ),
    UnsupportedToolEntry(
        "smartsheet", "Smartsheet", ("smartsheet.com",), "project_management"
    ),
    UnsupportedToolEntry(
        "productboard", "Productboard", ("productboard.com",), "project_management"
    ),
    UnsupportedToolEntry("canny", "Canny", ("canny.io",), "project_management"),
    UnsupportedToolEntry(
        "dropbox", "Dropbox", ("dropbox.com", "dropboxmail.com"), "storage"
    ),
    UnsupportedToolEntry("box", "Box", ("box.com",), "storage"),
    UnsupportedToolEntry(
        "docusign", "DocuSign", ("docusign.net", "docusign.com"), "docs"
    ),
    UnsupportedToolEntry("pandadoc", "PandaDoc", ("pandadoc.com",), "docs"),
    # Design & Video
    UnsupportedToolEntry("figma", "Figma", ("figma.com",), "design"),
    UnsupportedToolEntry("adobe", "Adobe", ("adobe.com",), "design"),
    UnsupportedToolEntry("framer", "Framer", ("framer.com",), "design"),
    UnsupportedToolEntry(
        "lucidchart", "Lucid", ("lucid.co", "lucidchart.com"), "design"
    ),
    UnsupportedToolEntry("loom", "Loom", ("loom.com",), "video"),
    UnsupportedToolEntry("zoom", "Zoom", ("zoom.us", "zoom.com"), "video"),
    UnsupportedToolEntry("descript", "Descript", ("descript.com",), "video"),
    UnsupportedToolEntry("vimeo", "Vimeo", ("vimeo.com",), "video"),
    UnsupportedToolEntry("mux", "Mux", ("mux.com",), "video"),
    UnsupportedToolEntry("pitch", "Pitch", ("pitch.com",), "docs"),
    UnsupportedToolEntry("gamma", "Gamma", ("gamma.app",), "docs"),
    # CRM, Sales & Support
    UnsupportedToolEntry("salesforce", "Salesforce", ("salesforce.com",), "crm"),
    UnsupportedToolEntry("zoho", "Zoho", ("zoho.com", "zohocorp.com"), "crm"),
    UnsupportedToolEntry("close", "Close", ("close.com",), "crm"),
    UnsupportedToolEntry("folk", "Folk", ("folk.app",), "crm"),
    UnsupportedToolEntry(
        "freshdesk", "Freshworks", ("freshdesk.com", "freshworks.com"), "support"
    ),
    UnsupportedToolEntry(
        "helpscout", "Help Scout", ("helpscout.net", "helpscout.com"), "support"
    ),
    UnsupportedToolEntry("front", "Front", ("frontapp.com", "front.com"), "support"),
    UnsupportedToolEntry("crisp", "Crisp", ("crisp.chat",), "support"),
    UnsupportedToolEntry("outreach", "Outreach", ("outreach.io",), "sales"),
    UnsupportedToolEntry("salesloft", "Salesloft", ("salesloft.com",), "sales"),
    UnsupportedToolEntry("lemlist", "lemlist", ("lemlist.com",), "sales"),
    UnsupportedToolEntry("instantly", "Instantly", ("instantly.ai",), "sales"),
    # Marketing, Email & Forms
    UnsupportedToolEntry(
        "sendgrid", "SendGrid", ("sendgrid.com", "sendgrid.net"), "email"
    ),
    UnsupportedToolEntry("resend", "Resend", ("resend.com",), "email"),
    UnsupportedToolEntry("postmark", "Postmark", ("postmarkapp.com",), "email"),
    UnsupportedToolEntry("loops", "Loops", ("loops.so",), "marketing"),
    UnsupportedToolEntry("beehiiv", "beehiiv", ("beehiiv.com",), "marketing"),
    UnsupportedToolEntry("braze", "Braze", ("braze.com",), "marketing"),
    UnsupportedToolEntry("typeform", "Typeform", ("typeform.com",), "forms"),
    UnsupportedToolEntry("tally", "Tally", ("tally.so",), "forms"),
    UnsupportedToolEntry(
        "surveymonkey", "SurveyMonkey", ("surveymonkey.com",), "forms"
    ),
    UnsupportedToolEntry("twilio", "Twilio", ("twilio.com",), "communication"),
    # Ecommerce, CMS & Social
    UnsupportedToolEntry("shopify", "Shopify", ("shopify.com",), "ecommerce"),
    UnsupportedToolEntry("squarespace", "Squarespace", ("squarespace.com",), "cms"),
    UnsupportedToolEntry("sanity", "Sanity", ("sanity.io",), "cms"),
    UnsupportedToolEntry("contentful", "Contentful", ("contentful.com",), "cms"),
    UnsupportedToolEntry("ghost", "Ghost", ("ghost.org",), "cms"),
    UnsupportedToolEntry(
        "lemonsqueezy", "Lemon Squeezy", ("lemonsqueezy.com",), "payments"
    ),
    UnsupportedToolEntry("paddle", "Paddle", ("paddle.com",), "payments"),
    UnsupportedToolEntry("polar", "Polar", ("polar.sh",), "payments"),
    UnsupportedToolEntry("gumroad", "Gumroad", ("gumroad.com",), "ecommerce"),
    UnsupportedToolEntry("linkedin", "LinkedIn", ("linkedin.com",), "social"),
    UnsupportedToolEntry("hootsuite", "Hootsuite", ("hootsuite.com",), "social"),
    UnsupportedToolEntry("ahrefs", "Ahrefs", ("ahrefs.com",), "seo"),
    UnsupportedToolEntry("semrush", "Semrush", ("semrush.com",), "seo"),
    # Finance, HR & Recruiting. Gusto and Deel can be connected, but the people
    # their users employ sign in to them too, so neither list has them.
    UnsupportedToolEntry("wise", "Wise", ("wise.com",), "finance"),
    UnsupportedToolEntry("bill_com", "BILL", ("bill.com",), "finance"),
    UnsupportedToolEntry("expensify", "Expensify", ("expensify.com",), "finance"),
    UnsupportedToolEntry("carta", "Carta", ("carta.com",), "finance"),
    UnsupportedToolEntry("rippling", "Rippling", ("rippling.com",), "hr"),
    UnsupportedToolEntry("remote", "Remote", ("remote.com",), "hr"),
    UnsupportedToolEntry("ashby", "Ashby", ("ashbyhq.com",), "recruiting"),
    UnsupportedToolEntry("lever", "Lever", ("lever.co",), "recruiting"),
    UnsupportedToolEntry("bamboohr", "BambooHR", ("bamboohr.com",), "hr"),
    UnsupportedToolEntry("lattice", "Lattice", ("lattice.com",), "hr"),
    # Automation & Internal Tools
    UnsupportedToolEntry("n8n", "n8n", ("n8n.io",), "automation"),
    UnsupportedToolEntry("make", "Make", ("make.com",), "automation"),
    UnsupportedToolEntry("pipedream", "Pipedream", ("pipedream.com",), "automation"),
    UnsupportedToolEntry("retool", "Retool", ("retool.com",), "dev"),
    # Mobile & Domains
    UnsupportedToolEntry("expo", "Expo", ("expo.dev",), "mobile"),
    UnsupportedToolEntry("revenuecat", "RevenueCat", ("revenuecat.com",), "mobile"),
    UnsupportedToolEntry("namecheap", "Namecheap", ("namecheap.com",), "infra"),
    UnsupportedToolEntry("porkbun", "Porkbun", ("porkbun.com",), "infra"),
)


def _build_domain_index(
    entries: tuple[SupportedToolEntry, ...] | tuple[UnsupportedToolEntry, ...],
) -> dict[str, SupportedToolEntry | UnsupportedToolEntry]:
    index: dict[str, SupportedToolEntry | UnsupportedToolEntry] = {}
    for entry in entries:
        for domain in entry.domains:
            index[domain.lower()] = entry
    return index


SUPPORTED_BY_DOMAIN: dict[str, SupportedToolEntry] = _build_domain_index(
    SUPPORTED_TOOL_CATALOG
)  # type: ignore[assignment]
UNSUPPORTED_BY_DOMAIN: dict[str, UnsupportedToolEntry] = _build_domain_index(
    UNSUPPORTED_SAAS_CATALOG
)  # type: ignore[assignment]
SUPPORTED_BY_SLUG: dict[str, SupportedToolEntry] = {
    entry.slug: entry for entry in SUPPORTED_TOOL_CATALOG
}


def extract_domain(email_address: str) -> str:
    """Return the normalized lowercase full domain from an email address."""
    raw = email_address.strip().lower()
    if "@" not in raw:
        return ""
    domain = raw.rsplit("@", 1)[1].strip(" >\"'")
    if not domain or "." not in domain:
        return ""
    return domain.rstrip(".")


def extract_registrable_domain(domain_or_email: str) -> str:
    """Reduce a full host (e.g. ``mail.linear.app``) to its registrable domain,
    the one an organization registers, or ``""`` for a public suffix alone."""
    domain = (
        extract_domain(domain_or_email)
        if "@" in domain_or_email
        else domain_or_email.strip().lower().rstrip(".")
    )
    if not domain or "." not in domain:
        return ""
    return _registry_suffixes().privatesuffix(domain) or ""


# The Public Suffix List ships inside the package, so it refreshes with
# dependency bumps; built on first use rather than at import. Only its ICANN
# section: a hosting platform's suffix (``github.io``) is still one company's
# domain, and its senders are compared by it.
@functools.cache
def _registry_suffixes() -> PublicSuffixList:
    return PublicSuffixList(only_icann=True)


def _match_in_index(
    full_domain: str,
    index: dict[str, _EntryT],
) -> _EntryT | None:
    if not full_domain:
        return None
    parts = full_domain.lower().split(".")
    # Walk from most-specific to least-specific suffix so entries like
    # ``aws.amazon.com`` match before falling back to ``amazon.com``.
    for i in range(len(parts) - 1):
        candidate = ".".join(parts[i:])
        hit = index.get(candidate)
        if hit is not None:
            return hit
    return None


def match_supported_domain(full_domain: str) -> SupportedToolEntry | None:
    return _match_in_index(full_domain, SUPPORTED_BY_DOMAIN)


def match_unsupported_domain(full_domain: str) -> UnsupportedToolEntry | None:
    return _match_in_index(full_domain, UNSUPPORTED_BY_DOMAIN)
