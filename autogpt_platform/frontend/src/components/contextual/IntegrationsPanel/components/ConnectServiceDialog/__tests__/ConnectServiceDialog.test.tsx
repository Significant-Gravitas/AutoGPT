import { getGetV1ListProvidersMockHandler } from "@/app/api/__generated__/endpoints/integrations/integrations.msw";
import type { ProviderMetadata } from "@/app/api/__generated__/models/providerMetadata";
import { server } from "@/mocks/mock-server";
import {
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import { describe, expect, test } from "vitest";

import { ConnectServiceDialog } from "../ConnectServiceDialog";

function provider(
  name: string,
  overrides: Partial<ProviderMetadata> = {},
): ProviderMetadata {
  return {
    name,
    description: "Service",
    supported_auth_types: ["oauth2"],
    service: name,
    ...overrides,
  };
}

const PROVIDERS = [
  provider("mcp_1inch", {
    display_name: "1inch",
    supported_auth_types: [],
    service: "1inch",
    service_name: "1inch",
    mcp_server: {
      documentation_url: "https://1inch.io",
      setup_instructions: "Sign in.",
      connection_mode: "hosted",
      auth_methods: ["oauth"],
    },
  }),
  provider("aave", { description: "Lending markets" }),
  provider("airtable"),
  provider("discord"),
  provider("github"),
  provider("hubspot"),
  provider("linear"),
  provider("openai"),
  provider("twitter"),
  provider("google", { description: "Gmail, Drive, Calendar, Sheets" }),
  provider("notion"),
  provider("slack", { supported_auth_types: [] }),
  provider("zerobounce"),
];

function renderDialog() {
  server.use(getGetV1ListProvidersMockHandler(PROVIDERS));
  render(<ConnectServiceDialog open onOpenChange={() => {}} />);
}

function buttonsIn(list: HTMLElement) {
  return within(list)
    .getAllByRole("button")
    .map((button) => button.textContent);
}

function startingWith(...names: string[]) {
  return names.map((name) => expect.stringMatching(new RegExp(`^${name}`)));
}

describe("ConnectServiceDialog", () => {
  test("opens on popular services, with the rest in popularity order below", async () => {
    renderDialog();

    const popular = await screen.findByRole("region", { name: "Popular" });
    expect(buttonsIn(popular)).toEqual(
      startingWith(
        "Google",
        "GitHub",
        "Notion",
        "Linear",
        "Discord",
        "X",
        "HubSpot",
        "Airtable",
      ),
    );

    const more = screen.getByRole("region", { name: "More services" });
    expect(buttonsIn(more)).toEqual(
      startingWith("OpenAI", "ZeroBounce", "1inch", "Aave", "Slack"),
    );
  });

  test("renders Slack's catalog description in the list row and connect screen when native comes first with no description", async () => {
    const slackDescription =
      "Search public channels, files and people, and send messages.";
    server.use(
      getGetV1ListProvidersMockHandler([
        provider("slack", {
          description: null,
          supported_auth_types: [],
          service: "slack",
          service_name: "Slack",
          service_icon: "slack",
        }),
        provider("mcp_slack", {
          display_name: "Slack",
          description: slackDescription,
          supported_auth_types: [],
          service: "slack",
          service_name: "Slack",
          service_icon: "slack",
          mcp_server: {
            server_url: "https://mcp.slack.com/mcp",
            documentation_url: "https://docs.slack.dev/ai/slack-mcp-server/",
            setup_instructions: "Sign in to Slack.",
            connection_mode: "hosted",
            auth_methods: ["oauth", "bearer"],
            icon_id: "slack",
          },
        }),
      ]),
    );
    render(<ConnectServiceDialog open onOpenChange={() => {}} />);

    const popular = await screen.findByRole("region", { name: "Popular" });
    expect(within(popular).getByText(slackDescription)).toBeDefined();

    await userEvent.type(screen.getByLabelText("Search services"), "slack");

    await waitFor(() =>
      expect(screen.queryByRole("region", { name: "Popular" })).toBeNull(),
    );
    const dialog = screen.getByRole("dialog");
    const list = within(dialog).getByRole("list");
    const slackButton = within(list).getByRole("button", { name: /^Slack/ });
    expect(within(slackButton).getByText(slackDescription)).toBeDefined();
    expect(within(slackButton).queryByText("slack")).toBeNull();

    await userEvent.click(slackButton);

    expect(
      await screen.findByRole("heading", { name: "Slack", level: 2 }),
    ).toBeDefined();
    expect(screen.getByText(slackDescription)).toBeDefined();
  });

  test("ranks popular matches first when searching", async () => {
    renderDialog();
    await screen.findByRole("region", { name: "Popular" });

    await userEvent.type(screen.getByLabelText("Search services"), "o");

    await waitFor(() =>
      expect(screen.queryByRole("region", { name: "Popular" })).toBeNull(),
    );
    const dialog = screen.getByRole("dialog");
    expect(buttonsIn(within(dialog).getByRole("list"))).toEqual(
      startingWith(
        "Google",
        "Notion",
        "Discord",
        "HubSpot",
        "OpenAI",
        "ZeroBounce",
      ),
    );
  });

  test("says so when no service matches the search", async () => {
    renderDialog();
    await screen.findByRole("region", { name: "Popular" });

    await userEvent.type(screen.getByLabelText("Search services"), "qwxz");

    expect(await screen.findByText('No services match "qwxz"')).toBeDefined();
    expect(screen.queryByRole("region", { name: "Popular" })).toBeNull();
  });

  test("a popular service opens its connect step", async () => {
    renderDialog();
    const popular = await screen.findByRole("region", { name: "Popular" });

    await userEvent.click(
      within(popular).getByRole("button", { name: /^Google/ }),
    );

    expect(
      await screen.findByRole("button", { name: "Back to services" }),
    ).toBeDefined();
    expect(
      screen.getByRole("heading", { name: "Google", level: 2 }),
    ).toBeDefined();
  });

  test("finds services by common search aliases and punctuation-free names", async () => {
    server.use(
      getGetV1ListProvidersMockHandler([
        provider("microsoft", {
          description:
            "Outlook mail, calendar, files, Teams chats, Microsoft 365 Copilot and Work IQ",
        }),
        provider("mcp_highlevel", {
          display_name: "HighLevel",
          description: "CRM records and messaging",
          supported_auth_types: [],
          service: "highlevel",
          service_name: "HighLevel",
          mcp_server: {
            documentation_url: "https://help.gohighlevel.com/",
            setup_instructions: "Sign in.",
            connection_mode: "hosted",
            auth_methods: ["oauth"],
          },
        }),
        provider("quickbooks", {
          description: "Invoices, bills, customers and payments",
        }),
        provider("sam_gov", {
          description: "Federal contract notices",
          supported_auth_types: ["api_key"],
        }),
      ]),
    );
    render(<ConnectServiceDialog open onOpenChange={() => {}} />);

    const search = await screen.findByLabelText("Search services");
    const cases: [string, string][] = [
      ["outlook", "Microsoft"],
      ["gohighlevel", "HighLevel"],
      ["go high level", "HighLevel"],
      ["leadconnector", "HighLevel"],
      ["qbo", "QuickBooks"],
      ["intuit", "QuickBooks"],
      ["quickbooks online", "QuickBooks"],
      ["samgov", "SAM.gov"],
    ];

    for (const [query, expectedName] of cases) {
      await userEvent.clear(search);
      await userEvent.type(search, query);
      await waitFor(() => {
        const list = within(screen.getByRole("dialog")).getByRole("list");
        expect(buttonsIn(list)).toEqual(startingWith(expectedName));
      });
    }
  });
});
