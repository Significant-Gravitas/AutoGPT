/**
 * A catalogued MCP server that takes only a token (GitHub's hosted server)
 * through the chat's real connect path:
 *
 *     ToolChain → MCPSetupCard → ChainActionCard → McpConnectorRow → the API
 *
 * Its card used to open a sign-in the server refuses and then show that
 * refusal as an error before asking for the token.
 */

import CredentialsProvider from "@/providers/agent-credentials/credentials-provider";
import userEvent from "@testing-library/user-event";
import { HttpResponse, http } from "msw";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { server } from "@/mocks/mock-server";
import {
  cleanup,
  render,
  screen,
  waitFor,
} from "@/tests/integrations/test-utils";
import { CopilotChatActionsProvider } from "../../CopilotChatActionsProvider/CopilotChatActionsProvider";
import type { MessagePart } from "../../ChatMessagesContainer/helpers";
import { ToolChain } from "../ToolChain";

vi.mock("@/lib/auth/hooks/useAuth", () => ({
  useAuth: () => ({ isLoggedIn: true, isUserLoading: false, user: null }),
}));

const openOAuthPopup = vi.fn();
vi.mock("@/lib/oauth-popup", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/lib/oauth-popup")>()),
  preOpenOAuthPopup: () => null,
  openOAuthPopup: (...args: unknown[]) => openOAuthPopup(...args),
}));

vi.mock("@/components/molecules/Toast/use-toast", () => ({
  toast: vi.fn(),
  useToast: () => ({ toast: vi.fn() }),
  useToastOnFail: () => () => () => {},
}));

const GITHUB_MCP = "https://api.githubcopilot.com/mcp/";
const SETUP_INSTRUCTIONS =
  "Use a fine-grained personal access token limited to the repositories and permissions you need.";
const RETRY = "I've connected the integration. Please retry the same call.";

let oauthLoginCalls = 0;
let storedTokens: string[] = [];

function githubPart(): MessagePart {
  return {
    type: "tool-run_mcp_tool",
    toolCallId: "call-run_mcp_tool",
    state: "output-available",
    input: { server_url: GITHUB_MCP },
    output: {
      type: "setup_requirements",
      message: "To continue, add your GitHub access token.",
      session_id: "session-1",
      setup_info: {
        agent_id: GITHUB_MCP,
        agent_name: "GitHub",
        requirements: {},
        user_readiness: { has_all_credentials: false },
      },
      mcp_catalog: {
        auth_methods: ["bearer"],
        icon_id: "github",
        setup_instructions: SETUP_INSTRUCTIONS,
      },
    },
  } as unknown as MessagePart;
}

function renderChain() {
  const onSend = vi.fn();
  render(
    <CredentialsProvider>
      <CopilotChatActionsProvider onSend={onSend}>
        <ToolChain parts={[githubPart()]} isStreaming={false} />
      </CopilotChatActionsProvider>
    </CredentialsProvider>,
  );
  return { onSend };
}

describe("copilot connect card for a token-only MCP server", () => {
  beforeEach(() => {
    oauthLoginCalls = 0;
    storedTokens = [];
    openOAuthPopup.mockReset();
    server.use(
      http.get("*/api/integrations/providers", () => HttpResponse.json([])),
      http.get("*/api/integrations/providers/system", () =>
        HttpResponse.json([]),
      ),
      http.get("*/api/integrations/credentials", () => HttpResponse.json([])),
      http.post("*/api/mcp/oauth/login", () => {
        oauthLoginCalls += 1;
        return HttpResponse.json({ detail: "no_oauth" }, { status: 400 });
      }),
      http.post("*/api/mcp/discover-tools", () =>
        HttpResponse.json({ tools: [], server_name: "GitHub" }),
      ),
      http.post("*/api/mcp/token", async ({ request }) => {
        const body = (await request.json()) as { token: string };
        storedTokens.push(body.token);
        return HttpResponse.json({
          id: "cred-github",
          provider: "mcp",
          type: "oauth2",
          title: "GitHub",
          host: GITHUB_MCP,
        });
      }),
    );
  });

  afterEach(cleanup);

  it("names the server and shows its logo", async () => {
    renderChain();

    expect(await screen.findByText("GitHub")).toBeDefined();
    const logo = screen.getByAltText("GitHub logo");
    expect(logo.getAttribute("src")).toContain("github.png");
  });

  it("asks for the token without a sign-in or an error, and continues once added", async () => {
    const user = userEvent.setup();
    const { onSend } = renderChain();

    expect(screen.queryByRole("button", { name: "Connect" })).toBeNull();
    await user.click(await screen.findByRole("button", { name: "Add token" }));

    expect(screen.getByText(SETUP_INSTRUCTIONS)).toBeDefined();
    expect(screen.queryByRole("alert")).toBeNull();

    await user.type(
      screen.getByLabelText("API token for GitHub"),
      "github_pat_example",
    );
    await user.click(screen.getByRole("button", { name: "Use Token" }));

    await waitFor(() =>
      expect(storedTokens).toEqual(["Bearer github_pat_example"]),
    );
    await waitFor(() => expect(onSend).toHaveBeenCalledTimes(1));
    expect(onSend.mock.calls[0][0]).toBe(RETRY);
    expect(oauthLoginCalls).toBe(0);
    expect(openOAuthPopup).not.toHaveBeenCalled();
  });
});
