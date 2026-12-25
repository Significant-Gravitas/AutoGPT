import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";

import { getGetOauthGetOauthAppInfoMockHandler200 } from "@/app/api/__generated__/endpoints/oauth/oauth.msw";
import { server } from "@/mocks/mock-server";
import { cleanup, render, screen } from "@/tests/integrations/test-utils";
import AuthorizePage from "../page";

// Anyone can start a sign-in as a verified app and send the link on, so a
// verified app's page still asks the person to have started it themselves.

const mockUseSearchParams = vi.hoisted(() => vi.fn());

vi.mock("next/navigation", () => ({
  usePathname: () => "/auth/authorize",
  useRouter: () => ({
    back: vi.fn(),
    forward: vi.fn(),
    prefetch: vi.fn(),
    push: vi.fn(),
    refresh: vi.fn(),
    replace: vi.fn(),
  }),
  useSearchParams: mockUseSearchParams,
}));

const PAGE = "http://localhost/auth/authorize";
const realLocation = Object.getOwnPropertyDescriptor(window, "location")!;
const CLAUDE_CALLBACK = "https://claude.ai/api/mcp/auth_callback";
const STARTED_HERE =
  "Only continue if you just started this from Claude (claude.ai). If someone sent you this link, choose Deny.";

function openFor(redirectURI: string) {
  mockUseSearchParams.mockReturnValue(
    new URLSearchParams({
      client_id: "https://claude.ai/oauth/mcp-oauth-client-metadata",
      redirect_uri: redirectURI,
      scope: "IDENTITY",
      state: "state-1",
      code_challenge: "challenge",
    }),
  );
}

function serveClient(host: string, verified: boolean) {
  server.use(
    getGetOauthGetOauthAppInfoMockHandler200({
      name: "Claude",
      scopes: ["IDENTITY"],
      self_registered: true,
      client_host: host,
      verified,
    }),
  );
}

beforeEach(() => {
  vi.clearAllMocks();
  Object.defineProperty(window, "location", {
    configurable: true,
    value: { href: PAGE },
  });
});

afterEach(() => {
  cleanup();
  Object.defineProperty(window, "location", realLocation);
});

describe("AuthorizePage, for a verified app", () => {
  test("asks the person to have started it from the app's site", async () => {
    serveClient("claude.ai", true);
    openFor(CLAUDE_CALLBACK);

    render(<AuthorizePage />);

    expect(await screen.findByText(STARTED_HERE)).toBeDefined();
    expect(screen.queryByText("AutoGPT hasn't reviewed this app")).toBeNull();
  });

  test("leaves an unverified app to the unreviewed-app notice", async () => {
    serveClient("agents.example", false);
    openFor("https://agents.example/oauth/callback");

    render(<AuthorizePage />);

    expect(
      await screen.findByText("AutoGPT hasn't reviewed this app"),
    ).toBeDefined();
    expect(screen.queryByText(/Only continue if you just started/)).toBeNull();
  });

  test.each([
    [
      "http://localhost:8765/callback",
      "This goes back to an app on this computer",
    ],
    ["com.example.app:/callback", "This goes back to an app on this device"],
  ])(
    "leaves a verified app coming back to %s to its own notice",
    async (redirectURI, notice) => {
      serveClient("claude.ai", true);
      openFor(redirectURI);

      render(<AuthorizePage />);

      expect(await screen.findByText(notice)).toBeDefined();
      expect(
        screen.queryByText(/Only continue if you just started/),
      ).toBeNull();
    },
  );
});
