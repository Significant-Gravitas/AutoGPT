import { describe, expect, test } from "vitest";

import type { CredentialsMetaResponse } from "@/app/api/__generated__/models/credentialsMetaResponse";

import {
  formatProviderList,
  filterProviders,
  formatMaskedValue,
  formatProviderName,
  getAccessLeftNotice,
  getWebhooksLeftNotice,
  groupCredentialsByProvider,
  type CredentialView,
  type ProviderGroupView,
} from "../helpers";

function makeCred(
  overrides: Partial<CredentialsMetaResponse> = {},
): CredentialsMetaResponse {
  return {
    id: "id-1",
    provider: "github",
    type: "api_key",
    title: "Mock",
    scopes: null,
    username: null,
    host: null,
    is_managed: false,
    ...overrides,
  };
}

function makeView(overrides: Partial<CredentialView> = {}): CredentialView {
  return {
    id: "id-1",
    provider: "github",
    type: "api_key",
    title: "Mock",
    username: null,
    host: null,
    isManaged: false,
    isSignIn: false,
    blocksNote: null,
    ...overrides,
  };
}

describe("formatProviderName", () => {
  test("uses curated override when one exists", () => {
    expect(formatProviderName("github")).toBe("GitHub");
    expect(formatProviderName("d_id")).toBe("D-ID");
    expect(formatProviderName("twitter")).toBe("X");
    expect(formatProviderName("aiml_api")).toBe("AI/ML API");
    expect(formatProviderName("anysearch")).toBe("AnySearch");
    expect(formatProviderName("quickbooks")).toBe("QuickBooks");
    expect(formatProviderName("sam_gov")).toBe("SAM.gov");
    expect(formatProviderName("sandbox_co_in")).toBe("Sandbox.co.in");
    expect(formatProviderName("callrail")).toBe("CallRail");
    expect(formatProviderName("shipstation")).toBe("ShipStation");
    expect(formatProviderName("xai")).toBe("xAI");
  });

  test("title-cases unknown snake_case slugs", () => {
    expect(formatProviderName("foo_bar")).toBe("Foo Bar");
    expect(formatProviderName("hello-world")).toBe("Hello World");
  });

  // scripts/integration-logos.test.ts checks every MCP catalog entry.
  test("names an MCP catalog server without its mcp_ prefix", () => {
    expect(formatProviderName("mcp_amplitude")).toBe("Amplitude");
    expect(formatProviderName("mcp_apollo_io")).toBe("Apollo.io");
    expect(formatProviderName("mcp_hubspot")).toBe("HubSpot");
    expect(formatProviderName("mcp")).toBe("Mcp");
    expect(formatProviderName("mcp_")).toBe("Mcp");
  });

  test("keeps the brand's own spelling for MCP servers whose names don't title-case", () => {
    expect(formatProviderName("mcp_avalara_avatax")).toBe("Avalara AvaTax");
    expect(formatProviderName("mcp_bigcommerce")).toBe("BigCommerce");
    expect(formatProviderName("mcp_cal_com")).toBe("Cal.com");
    expect(formatProviderName("mcp_7shifts")).toBe("7shifts");
    expect(formatProviderName("mcp_efax")).toBe("eFax");
    expect(formatProviderName("mcp_ergo_next")).toBe("ERGO NEXT Insurance");
    expect(formatProviderName("mcp_highergov")).toBe("HigherGov");
    expect(formatProviderName("mcp_limble")).toBe("Limble CMMS");
    expect(formatProviderName("mcp_wordpress")).toBe("WordPress");
    expect(formatProviderName("wordpress")).toBe("WordPress");
    expect(formatProviderName("mcp_dsers")).toBe("DSers");
    expect(formatProviderName("mcp_bsport")).toBe("bsport");
    expect(formatProviderName("mcp_doorloop")).toBe("DoorLoop");
    expect(formatProviderName("mcp_godaddy")).toBe("GoDaddy");
    expect(formatProviderName("mcp_teamviewer")).toBe("TeamViewer");
    expect(formatProviderName("mcp_highlevel")).toBe("HighLevel");
    expect(formatProviderName("mcp_msg91")).toBe("MSG91");
    expect(formatProviderName("mcp_recruit_crm")).toBe("Recruit CRM");
    expect(formatProviderName("mcp_salarybox")).toBe("SalaryBox");
    expect(formatProviderName("mcp_stack")).toBe("STACK IQ");
    expect(formatProviderName("mcp_tiktok_ads")).toBe("TikTok for Business");
    expect(formatProviderName("mcp_wisk")).toBe("WISK");
    expect(formatProviderName("mcp_meta_ads")).toBe("Meta Ads");
    expect(formatProviderName("mcp_planning_center")).toBe("Planning Center");
  });

  test("reads no name off Object.prototype", () => {
    expect(formatProviderName("constructor")).toBe("Constructor");
    expect(formatProviderName("mcp_constructor")).toBe("Constructor");
  });

  test("returns empty string for non-string input — guards against provider.split TypeError", () => {
    expect(formatProviderName(undefined)).toBe("");
    expect(formatProviderName(null)).toBe("");
    expect(formatProviderName(42)).toBe("");
    expect(formatProviderName("")).toBe("");
  });
});

describe("formatProviderList", () => {
  test("names each service once, even when a skill lists its block and its MCP server", () => {
    expect(formatProviderList(["linear", "mcp_linear", "mcp_amplitude"])).toBe(
      "Linear and Amplitude",
    );
  });
});

describe("formatMaskedValue", () => {
  test("prefers username when present", () => {
    expect(formatMaskedValue(makeView({ username: "abhi" }))).toBe(
      "Username: abhi",
    );
  });

  test("falls back to host when no username", () => {
    expect(formatMaskedValue(makeView({ host: "example.com" }))).toBe(
      "example.com",
    );
  });

  test("returns type-specific copy for credentials with no username/host", () => {
    expect(formatMaskedValue(makeView({ type: "api_key" }))).toBe(
      "API key configured",
    );
    expect(formatMaskedValue(makeView({ type: "oauth2" }))).toBe(
      "Connected via OAuth",
    );
    expect(formatMaskedValue(makeView({ type: "user_password" }))).toBe(
      "Username/password set",
    );
  });
});

describe("groupCredentialsByProvider", () => {
  test("groups credentials by provider id and sorts groups by display name", () => {
    const groups = groupCredentialsByProvider([
      makeCred({ id: "a", provider: "openai" }),
      makeCred({ id: "b", provider: "github", title: "Personal" }),
      makeCred({ id: "c", provider: "github", title: "Work" }),
    ]);
    expect(groups.map((g) => g.id)).toEqual(["github", "openai"]);
    expect(groups[0].credentials.map((c) => c.id)).toEqual(["b", "c"]);
  });

  test("groups ChatGPT and API-key credentials under OpenAI without changing their providers", () => {
    const groups = groupCredentialsByProvider([
      makeCred({
        id: "api-key",
        provider: "openai",
        type: "api_key",
        title: "OpenAI key",
      }),
      makeCred({
        id: "chatgpt",
        provider: "codex",
        type: "oauth2",
        title: "ChatGPT for Codex",
      }),
    ]);

    expect(groups).toHaveLength(1);
    expect(groups[0].id).toBe("openai");
    expect(groups[0].name).toBe("OpenAI");
    expect(
      groups[0].credentials.map((credential) => credential.provider),
    ).toEqual(["openai", "codex"]);
  });

  test("falls back to formatted provider name when title is missing", () => {
    const groups = groupCredentialsByProvider([
      makeCred({ provider: "github", title: null }),
    ]);
    expect(groups[0].credentials[0].title).toBe("GitHub");
  });

  test("files a credential under the service the backend names", () => {
    const groups = groupCredentialsByProvider([
      makeCred({
        id: "key",
        provider: "linear",
        title: "Linear key",
        service: "linear",
        service_icon: "linear",
      }),
      makeCred({
        id: "server",
        provider: "mcp",
        type: "oauth2",
        title: "MCP: mcp.linear.app",
        service: "linear",
        service_name: "Linear",
        service_icon: "linear",
      }),
    ]);

    expect(groups).toHaveLength(1);
    expect(groups[0]).toMatchObject({
      id: "linear",
      name: "Linear",
      logoUrl: "/integrations/linear.png",
    });
    expect(groups[0].credentials.map((c) => c.id)).toEqual(["key", "server"]);
  });

  test("strips redundant '<ProviderName>: ' prefix from per-credential titles", () => {
    // The row already lives under the service group, so a title like
    // ``"MCP: <hostname>"`` or ``"GitHub: octocat"`` duplicates the
    // group label.  Strip generically using the formatted provider name.
    const groups = groupCredentialsByProvider([
      makeCred({
        id: "1",
        provider: "mcp",
        title: "MCP: mcp.sentry.dev",
        service: "sentry",
        service_name: "Sentry",
        service_icon: "sentry",
      }),
      makeCred({
        id: "2",
        provider: "github",
        title: "GitHub: octocat",
      }),
      makeCred({
        id: "3",
        provider: "github",
        title: "Personal",
      }),
    ]);
    const sentry = groups.find((g) => g.id === "sentry");
    const github = groups.find((g) => g.id === "github");
    expect(sentry?.name).toBe("Sentry");
    expect(sentry?.credentials[0].title).toBe("mcp.sentry.dev");
    expect(github?.credentials.find((c) => c.id === "2")?.title).toBe(
      "octocat",
    );
    // Title without the prefix is left alone.
    expect(github?.credentials.find((c) => c.id === "3")?.title).toBe(
      "Personal",
    );
  });
});

describe("filterProviders", () => {
  const providers: ProviderGroupView[] = [
    {
      id: "github",
      name: "GitHub",
      credentials: [makeView({ id: "g1", title: "Personal" })],
    },
    {
      id: "acai",
      name: "Açaí",
      credentials: [makeView({ id: "a1", title: "Smoothie" })],
    },
    {
      id: "openai",
      name: "OpenAI",
      credentials: [
        makeView({ id: "o1", title: "Work key", username: "Abhi" }),
      ],
    },
  ];

  test("returns the full list when query is blank", () => {
    expect(filterProviders(providers, "")).toEqual(providers);
    expect(filterProviders(providers, "   ")).toEqual(providers);
  });

  test("keeps a connected xAI key when searching for Grok", () => {
    const xai = {
      id: "xai",
      name: "xAI",
      credentials: [makeView({ id: "x1", title: "Work" })],
    };

    expect(filterProviders([...providers, xai], "grok")).toEqual([xai]);
  });

  test("matches by provider name case-insensitively", () => {
    const result = filterProviders(providers, "github");
    expect(result.map((p) => p.id)).toEqual(["github"]);
  });

  test("matches accented provider names against unaccented queries (NFKD)", () => {
    const result = filterProviders(providers, "acai");
    expect(result.map((p) => p.id)).toEqual(["acai"]);
  });

  test("matches accented queries against unaccented names (NFKD)", () => {
    const ascii: ProviderGroupView[] = [
      { id: "acai", name: "Acai", credentials: [makeView({ id: "x" })] },
    ];
    expect(filterProviders(ascii, "Açaí").map((p) => p.id)).toEqual(["acai"]);
  });

  test("matches inside credential titles when provider name does not match", () => {
    const result = filterProviders(providers, "personal");
    expect(result.map((p) => p.id)).toEqual(["github"]);
    expect(result[0].credentials.map((c) => c.id)).toEqual(["g1"]);
  });

  test("matches inside credential usernames", () => {
    const result = filterProviders(providers, "abhi");
    expect(result.map((p) => p.id)).toEqual(["openai"]);
  });

  test("returns empty list when nothing matches", () => {
    expect(filterProviders(providers, "no-such-thing")).toEqual([]);
  });

  test("matches common search aliases and punctuation-free service names", () => {
    const live: ProviderGroupView[] = [
      {
        id: "microsoft",
        name: "Microsoft",
        credentials: [
          makeView({ id: "m1", provider: "microsoft", title: "Work" }),
        ],
      },
      {
        id: "highlevel",
        name: "HighLevel",
        credentials: [makeView({ id: "h1", provider: "mcp", title: "Agency" })],
      },
      {
        id: "quickbooks",
        name: "QuickBooks",
        credentials: [
          makeView({ id: "q1", provider: "quickbooks", title: "Acme" }),
        ],
      },
      {
        id: "sam_gov",
        name: "SAM.gov",
        credentials: [
          makeView({ id: "s1", provider: "sam_gov", title: "Gov" }),
        ],
      },
    ];

    expect(filterProviders(live, "outlook").map((p) => p.id)).toEqual([
      "microsoft",
    ]);
    expect(filterProviders(live, "gohighlevel").map((p) => p.id)).toEqual([
      "highlevel",
    ]);
    expect(filterProviders(live, "go high level").map((p) => p.id)).toEqual([
      "highlevel",
    ]);
    expect(filterProviders(live, "leadconnector").map((p) => p.id)).toEqual([
      "highlevel",
    ]);
    expect(filterProviders(live, "qbo").map((p) => p.id)).toEqual([
      "quickbooks",
    ]);
    expect(filterProviders(live, "intuit").map((p) => p.id)).toEqual([
      "quickbooks",
    ]);
    expect(filterProviders(live, "quickbooks online").map((p) => p.id)).toEqual(
      ["quickbooks"],
    );
    expect(filterProviders(live, "samgov").map((p) => p.id)).toEqual([
      "sam_gov",
    ]);
  });
});

describe("getAccessLeftNotice", () => {
  test("is only for logins that a business ends at Meta", () => {
    expect(getAccessLeftNotice(["github", "facebook"])).toContain(
      "remove it in Meta Business settings",
    );
    expect(getAccessLeftNotice(["instagram"])).toBeDefined();
    expect(getAccessLeftNotice(["github"])).toBeUndefined();
    expect(getAccessLeftNotice([])).toBeUndefined();
  });
});

describe("getWebhooksLeftNotice", () => {
  test("names one provider, or each of several once", () => {
    expect(getWebhooksLeftNotice(["github", "github"])).toBe(
      "We couldn't remove the webhook at GitHub, so it may still be listed there; it no longer starts anything.",
    );
    expect(getWebhooksLeftNotice(["github", "airtable"])).toBe(
      "We couldn't remove the webhooks at GitHub and Airtable, so they may still be listed there; they no longer start anything.",
    );
  });
});
