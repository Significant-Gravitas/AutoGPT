import { render, screen } from "@/tests/integrations/test-utils";
import { describe, expect, test, vi } from "vitest";

import type { ConnectableProvider } from "../../helpers";
import { ProviderRow } from "../ProviderRow";

function makeProvider(
  overrides: Partial<ConnectableProvider> = {},
): ConnectableProvider {
  return {
    id: "mcp_pandadoc",
    serviceId: "pandadoc",
    name: "PandaDoc",
    description: "Create and send documents",
    supportedAuthTypes: [],
    ...overrides,
  };
}

describe("ProviderRow", () => {
  test("does not show Setup required badge for a hosted MCP server", () => {
    render(
      <ProviderRow
        offReason={null}
        provider={makeProvider({
          id: "mcp_notion",
          serviceId: "notion",
          name: "Notion",
          mcpServer: {
            server_url: "https://mcp.notion.com/mcp",
            documentation_url: "https://developers.notion.com/docs/mcp",
            setup_instructions: "Sign in to Notion.",
            connection_mode: "hosted",
            auth_methods: ["oauth"],
          },
        })}
        onSelect={vi.fn()}
      />,
    );

    expect(screen.queryByText("Setup required")).toBeNull();
  });

  test("does not show Setup required badge for an MCP server with preset region options", () => {
    render(
      <ProviderRow
        offReason={null}
        provider={makeProvider({
          mcpServer: {
            server_url: null,
            documentation_url: "https://developers.pandadoc.com/docs/mcp",
            setup_instructions:
              "Choose Global for app.pandadoc.com or EU for app.pandadoc.eu.",
            connection_mode: "custom",
            auth_methods: ["oauth"],
            server_url_options: [
              { label: "Global", url: "https://mcp.pandadoc.com/v1/mcp" },
              { label: "EU", url: "https://mcp.pandadoc.eu/v1/mcp" },
            ],
          },
        })}
        onSelect={vi.fn()}
      />,
    );

    expect(screen.queryByText("Setup required")).toBeNull();
  });

  test("shows Setup required badge for a custom-URL-only MCP server", () => {
    render(
      <ProviderRow
        offReason={null}
        provider={makeProvider({
          id: "mcp_chargebee",
          serviceId: "chargebee",
          name: "Chargebee",
          mcpServer: {
            server_url: null,
            documentation_url: "https://www.chargebee.com/docs",
            setup_instructions: "Enable MCP in your Chargebee site.",
            connection_mode: "custom",
            auth_methods: ["bearer"],
          },
        })}
        onSelect={vi.fn()}
      />,
    );

    expect(screen.getByText("Setup required")).toBeDefined();
  });

  test("shows Setup required badge when custom server_url_options is empty", () => {
    render(
      <ProviderRow
        offReason={null}
        provider={makeProvider({
          id: "mcp_sourcegraph",
          serviceId: "sourcegraph",
          name: "Sourcegraph",
          mcpServer: {
            server_url: null,
            documentation_url: "https://sourcegraph.com/docs",
            setup_instructions: "Enter your Sourcegraph instance URL.",
            connection_mode: "custom",
            auth_methods: ["oauth"],
            server_url_options: [],
          },
        })}
        onSelect={vi.fn()}
      />,
    );

    expect(screen.getByText("Setup required")).toBeDefined();
  });

  test("does not show Setup required badge for a native provider", () => {
    render(
      <ProviderRow
        offReason={null}
        provider={makeProvider({
          id: "github",
          serviceId: "github",
          name: "GitHub",
          supportedAuthTypes: ["oauth2"],
        })}
        onSelect={vi.fn()}
      />,
    );

    expect(screen.queryByText("Setup required")).toBeNull();
  });
});
