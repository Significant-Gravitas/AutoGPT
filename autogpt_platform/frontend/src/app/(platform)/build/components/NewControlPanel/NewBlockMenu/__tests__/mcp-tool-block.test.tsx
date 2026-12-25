import { ReactFlowProvider } from "@xyflow/react";
import { beforeEach, describe, expect, test, vi } from "vitest";
import { fireEvent, render, screen } from "@/tests/integrations/test-utils";

import { postV2DiscoverAvailableToolsOnAnMcpServer } from "@/app/api/__generated__/endpoints/mcp/mcp";
import type { BlockInfo } from "@/app/api/__generated__/models/blockInfo";
import { useNodeStore } from "../../../../stores/nodeStore";
import { Block } from "../Block";

vi.mock("@/app/api/__generated__/endpoints/mcp/mcp", () => ({
  postV2DiscoverAvailableToolsOnAnMcpServer: vi.fn(),
  postV2InitiateOauthLoginForAnMcpServer: vi.fn(),
  postV2ExchangeOauthCodeForMcpTokens: vi.fn(),
  postV2StoreABearerTokenForAnMcpServer: vi.fn(),
}));

const SERVER_URL = "https://public.example.com/mcp";

const mcpToolBlock: BlockInfo = {
  id: "a0a4b1c2-d3e4-4f56-a7b8-c9d0e1f2a3b4",
  name: "MCPToolBlock",
  description: "Connect to any MCP server and execute its tools.",
  inputSchema: {},
  outputSchema: {},
  costs: [],
  categories: [],
  contributors: [],
  staticOutput: false,
  uiType: "MCP Tool",
};

beforeEach(() => {
  useNodeStore.setState({ nodes: [] });
});

describe("adding an MCP Tool step from the block menu", () => {
  // `credentials_optional` means "skip this step when its credential is
  // missing", and an MCP Tool step is never skipped: it runs without one.
  test("names the step after its tool and leaves its credential unmarked", async () => {
    vi.mocked(postV2DiscoverAvailableToolsOnAnMcpServer).mockResolvedValueOnce({
      status: 200,
      data: {
        tools: [
          {
            name: "get_weather",
            description: "The weather in a city",
            input_schema: { type: "object", properties: {} },
          },
        ],
        server_name: "Public Server",
      },
      headers: new Headers(),
    } as never);
    render(
      <ReactFlowProvider>
        <Block title="MCP Tool" blockData={mcpToolBlock} />
      </ReactFlowProvider>,
    );

    fireEvent.click(screen.getByRole("button", { name: /^MCP Tool/ }));
    fireEvent.change(await screen.findByLabelText("Server URL"), {
      target: { value: SERVER_URL },
    });
    fireEvent.click(screen.getByRole("button", { name: "Discover Tools" }));
    fireEvent.click(
      await screen.findByRole("button", { name: /^get_weather/ }),
    );
    fireEvent.click(await screen.findByRole("button", { name: "Add Block" }));

    const [step] = useNodeStore.getState().nodes;
    expect(step.data.hardcodedValues.server_url).toBe(SERVER_URL);
    expect(step.data.metadata?.customized_name).toBe(
      "Public Server: Get Weather",
    );
    expect(step.data.metadata).not.toHaveProperty("credentials_optional");
  });
});
