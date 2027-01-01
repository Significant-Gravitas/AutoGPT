import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";

import {
  getGetOauthGetOauthAppInfoMockHandler200,
  getPostOauthAuthorizeMockHandler200,
} from "@/app/api/__generated__/endpoints/oauth/oauth.msw";
import { server } from "@/mocks/mock-server";
import {
  cleanup,
  fireEvent,
  render,
  screen,
  waitFor,
} from "@/tests/integrations/test-utils";
import AuthorizePage from "../page";

// Some MCP clients, Muse among them, add offline_access to the permissions
// they ask for. It asks for a refresh token, which every sign-in gets.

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

const REGISTERED = "https://app.example.com/callback";
const PAGE = "http://localhost/auth/authorize";
const realLocation = Object.getOwnPropertyDescriptor(window, "location")!;

function openAskingFor(scope: string) {
  mockUseSearchParams.mockReturnValue(
    new URLSearchParams({
      client_id: "client-1",
      redirect_uri: REGISTERED,
      scope,
      state: "state-1",
      code_challenge: "challenge",
    }),
  );
}

beforeEach(() => {
  vi.clearAllMocks();
  Object.defineProperty(window, "location", {
    configurable: true,
    value: { href: PAGE },
  });
  server.use(
    getGetOauthGetOauthAppInfoMockHandler200({
      name: "Example App",
      scopes: ["IDENTITY", "READ_LIBRARY"],
      self_registered: false,
    }),
  );
});

afterEach(() => {
  cleanup();
  Object.defineProperty(window, "location", realLocation);
});

describe("AuthorizePage, when the app asks for offline_access", () => {
  test("approves the app's permissions without listing or sending offline_access", async () => {
    const approvals: unknown[] = [];
    const backendRedirect = `${REGISTERED}?code=code-1&state=state-1`;
    server.use(
      getPostOauthAuthorizeMockHandler200(async ({ request }) => {
        approvals.push(await request.json());
        return { redirect_url: backendRedirect };
      }),
    );
    openAskingFor("IDENTITY offline_access READ_LIBRARY");

    render(<AuthorizePage />);
    fireEvent.click(await screen.findByRole("button", { name: "Authorize" }));

    await waitFor(() => expect(window.location.href).toBe(backendRedirect));
    expect(screen.queryByText("Invalid Scopes")).toBeNull();
    expect(
      screen.getByText("View your user ID, e-mail, and timezone"),
    ).toBeDefined();
    expect(screen.queryByText("offline_access")).toBeNull();
    expect(approvals).toEqual([
      expect.objectContaining({ scopes: ["IDENTITY", "READ_LIBRARY"] }),
    ]);
  });

  test("still stops at a permission the app isn't allowed", async () => {
    openAskingFor("IDENTITY offline_access MANAGE_INTEGRATIONS");

    render(<AuthorizePage />);

    expect(await screen.findByText("Invalid Scopes")).toBeDefined();
    expect(
      screen.getByText(
        "The application is requesting scopes it is not authorized for: MANAGE_INTEGRATIONS",
      ),
    ).toBeDefined();
  });

  test.each(["offline_access", " "])(
    "reads %j as no permission asked for",
    async (scope) => {
      openAskingFor(scope);

      render(<AuthorizePage />);

      expect(
        await screen.findByText("Missing required parameters: scope"),
      ).toBeDefined();
      expect(screen.queryByRole("button", { name: "Authorize" })).toBeNull();
    },
  );
});
