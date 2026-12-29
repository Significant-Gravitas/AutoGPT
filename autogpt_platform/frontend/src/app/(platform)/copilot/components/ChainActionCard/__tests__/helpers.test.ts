import type { ProviderMetadata } from "@/app/api/__generated__/models/providerMetadata";
import { describe, expect, it, vi } from "vitest";
import {
  formatInputsTitle,
  toConnectorRows,
  type ConnectorRequest,
} from "../helpers";

function connectorRequest(
  overrides: Partial<ConnectorRequest> = {},
): ConnectorRequest {
  return {
    id: "req-1",
    fields: [
      [
        "credentials",
        {
          credentials_provider: ["github"],
          credentials_types: ["api_key"],
        },
      ],
    ],
    selected: {},
    onChange: vi.fn(),
    onConnected: vi.fn(),
    ...overrides,
  };
}

describe("formatInputsTitle", () => {
  it("converts a block class name to spaced words without the Block suffix", () => {
    expect(formatInputsTitle("SendDiscordMessageBlock")).toBe(
      "Send Discord Message",
    );
  });

  it("converts underscores to spaces", () => {
    expect(formatInputsTitle("my_agent_name")).toBe("my agent name");
  });

  it("passes agent names with regular spacing through unchanged", () => {
    expect(formatInputsTitle("Market Research Agent")).toBe(
      "Market Research Agent",
    );
  });

  it("falls back to the original name when stripping leaves nothing", () => {
    expect(formatInputsTitle("Block")).toBe("Block");
  });
});

describe("toConnectorRows", () => {
  it("keeps a selected Discord bot token out of a later OAuth request", () => {
    const bot = { id: "bot", provider: "discord", type: "api_key" as const };
    function discordRequest(types: string[]): ConnectorRequest {
      return connectorRequest({
        id: types.join("-"),
        fields: [
          [
            "credentials",
            { credentials_provider: ["discord"], credentials_types: types },
          ],
        ],
      });
    }
    const first = discordRequest(["api_key"]);
    first.selected = { credentials: bot };
    const later = discordRequest(["oauth2"]);
    const rows = toConnectorRows([first, later], []);

    expect(rows[0].fillMissing).toBeUndefined();
    expect(rows).toHaveLength(2);
    expect(rows[1].selected).toBeUndefined();
  });

  it("fills only MCP OAuth requests for the same full server URL", () => {
    function mcp(id: string, url: string): ConnectorRequest {
      return connectorRequest({
        id,
        fields: [
          [
            "credentials",
            {
              credentials_provider: ["mcp"],
              credentials_types: ["oauth2"],
              discriminator_values: [url],
            },
          ],
        ],
      });
    }
    const url = "https://example.com/a/mcp";
    const first = mcp("a", url);
    const credential = {
      id: "a-key",
      provider: "mcp",
      type: "oauth2" as const,
    };
    first.selected = { credentials: credential };
    const same = mcp("same", url);
    const otherPath = mcp("path", "https://example.com/b/mcp");
    const otherHost = mcp("host", "https://other.example.com/a/mcp");
    const rows = toConnectorRows([first, otherPath, otherHost, same], []);
    rows[0].fillMissing?.();
    expect(same.onChange).toHaveBeenCalledWith("credentials", credential);
    expect(otherPath.onChange).not.toHaveBeenCalled();
    expect(otherHost.onChange).not.toHaveBeenCalled();
    expect(rows).toHaveLength(3);
  });

  it("keeps HTTP credentials for different hosts in separate named rows", () => {
    function httpRequest(id: string, url: string) {
      return connectorRequest({
        id,
        fields: [
          [
            "credentials",
            {
              credentials_provider: ["http"],
              credentials_types: ["host_scoped"],
              discriminator_values: [url],
            },
          ],
        ],
      });
    }
    const linear = httpRequest("linear", "https://api.linear.app/graphql");
    const github = httpRequest("github", "https://api.github.com/repos");
    const rows = toConnectorRows([linear, github], []);
    expect(rows).toHaveLength(2);
    expect(rows[0].displayName).toBe("Linear");
    expect(rows[1].displayName).toBe("GitHub");
    rows[0].select({ id: "linear-key", provider: "http", type: "host_scoped" });
    expect(linear.onChange).toHaveBeenCalledOnce();
    expect(github.onChange).not.toHaveBeenCalled();
  });

  it("merges HTTP requests for the same host despite different paths", () => {
    function request(url: string) {
      return connectorRequest({
        fields: [
          [
            "credentials",
            {
              credentials_provider: ["http"],
              credentials_types: ["host_scoped"],
              discriminator_values: [url],
            },
          ],
        ],
      });
    }
    const first = request("https://api.linear.app/graphql");
    const second = request("https://api.linear.app/other");
    const rows = toConnectorRows([first, second], []);
    expect(rows).toHaveLength(1);
    rows[0].select({ id: "key", provider: "http", type: "host_scoped" });
    expect(first.onChange).toHaveBeenCalledOnce();
    expect(second.onChange).toHaveBeenCalledOnce();
  });

  it("merges requests asking for the same provider into one row", () => {
    const first = connectorRequest({ id: "req-1" });
    const second = connectorRequest({ id: "req-2" });

    const rows = toConnectorRows([first, second], []);

    expect(rows).toHaveLength(1);
    expect(rows[0].provider).toBe("github");
  });

  it("keeps every credential a merged card reported refused, once each", () => {
    const rows = toConnectorRows(
      [
        connectorRequest({ id: "req-1", rejectedCredentialId: "cred-a" }),
        connectorRequest({ id: "req-2" }),
        connectorRequest({ id: "req-3", rejectedCredentialId: "cred-a" }),
        connectorRequest({ id: "req-4", rejectedCredentialId: "cred-b" }),
      ],
      [],
    );

    expect(rows[0].rejectedCredentialIds).toEqual(["cred-a", "cred-b"]);
  });

  it("asks for the union of the scopes every card needs", () => {
    const first = connectorRequest({
      id: "req-1",
      fields: [
        [
          "credentials",
          {
            credentials_provider: ["github"],
            credentials_types: ["oauth2"],
            credentials_scopes: ["repo"],
          },
        ],
      ],
    });
    const second = connectorRequest({
      id: "req-2",
      fields: [
        [
          "credentials",
          {
            credentials_provider: ["github"],
            credentials_types: ["oauth2"],
            credentials_scopes: ["repo", "workflow"],
          },
        ],
      ],
    });

    const [row] = toConnectorRows([first, second], []);

    // Keeping only the first card's scopes leaves the second permanently
    // unsatisfiable, and with auto-proceed it never sends.
    expect(row.schema.credentials_scopes).toEqual(["repo", "workflow"]);
  });

  it("leaves the schema alone when no card asks for scopes", () => {
    const first = connectorRequest({ id: "req-1" });
    const second = connectorRequest({ id: "req-2" });

    const [row] = toConnectorRows([first, second], []);

    expect(row.schema.credentials_scopes).toBeUndefined();
  });

  it("fans a selection out to every request asking for the provider", () => {
    const first = connectorRequest({ id: "req-1" });
    const second = connectorRequest({ id: "req-2" });
    const credential = {
      id: "cred-1",
      provider: "github",
      type: "api_key" as const,
    };

    const [row] = toConnectorRows([first, second], []);
    row.select(credential);

    expect(first.onChange).toHaveBeenCalledWith("credentials", credential);
    expect(second.onChange).toHaveBeenCalledWith("credentials", credential);
  });

  it("drops fields whose provider cannot be resolved", () => {
    const request = connectorRequest({
      fields: [["credentials", { credentials_types: ["api_key"] }]],
    });

    expect(toConnectorRows([request], [])).toHaveLength(0);
  });

  it("prefers the provider metadata description over the schema description", () => {
    const request = connectorRequest({
      fields: [
        [
          "credentials",
          {
            credentials_provider: ["github"],
            description: "From the schema",
          },
        ],
      ],
    });
    const providers: ProviderMetadata[] = [
      { name: "github", description: "From the metadata" },
    ];

    const [row] = toConnectorRows([request], providers);

    expect(row.description).toBe("From the metadata");
    expect(row.displayName).toBe("GitHub");
  });

  it("falls back to the schema description, then to null", () => {
    const withSchemaDescription = connectorRequest({
      fields: [
        [
          "credentials",
          {
            credentials_provider: ["github"],
            description: "From the schema",
          },
        ],
      ],
    });
    expect(toConnectorRows([withSchemaDescription], [])[0].description).toBe(
      "From the schema",
    );

    const withoutDescription = connectorRequest();
    expect(toConnectorRows([withoutDescription], [])[0].description).toBeNull();
  });

  it("keeps the first selected credential for the provider", () => {
    const credential = {
      id: "cred-1",
      provider: "github",
      type: "api_key" as const,
    };
    const withSelection = connectorRequest({
      id: "req-1",
      selected: { credentials: credential },
    });
    const withoutSelection = connectorRequest({ id: "req-2" });

    const [row] = toConnectorRows([withSelection, withoutSelection], []);

    expect(row.selected).toEqual(credential);
  });

  it("formats unknown provider slugs into title case display names", () => {
    const request = connectorRequest({
      fields: [
        ["credentials", { credentials_provider: ["my_custom_service"] }],
      ],
    });

    expect(toConnectorRows([request], [])[0].displayName).toBe(
      "My Custom Service",
    );
  });
});
