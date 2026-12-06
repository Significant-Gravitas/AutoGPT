import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";

import {
  getGetOauthGetOauthAppInfoMockHandler200,
  getGetOauthGetOauthAppInfoMockHandler400,
  getPostOauthDenyAuthorizationMockHandler200,
} from "@/app/api/__generated__/endpoints/oauth/oauth.msw";
import { server } from "@/mocks/mock-server";
import {
  fireEvent,
  render,
  screen,
  waitFor,
} from "@/tests/integrations/test-utils";
import AuthorizePage from "../page";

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
const REGISTERED = "https://app.example.com/callback";
const realLocation = Object.getOwnPropertyDescriptor(window, "location")!;

function openWith(redirectURI: string, clientID = "client-1") {
  mockUseSearchParams.mockReturnValue(
    new URLSearchParams({
      client_id: clientID,
      redirect_uri: redirectURI,
      scope: "IDENTITY",
      state: "state-1",
      code_challenge: "challenge",
    }),
  );
}

function serveAppInfo() {
  server.use(
    getGetOauthGetOauthAppInfoMockHandler200({
      name: "Example App",
      scopes: ["IDENTITY"],
      self_registered: false,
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
  Object.defineProperty(window, "location", realLocation);
});

describe("AuthorizePage", () => {
  test("describes the Local PC scope as the connection it grants", async () => {
    mockUseSearchParams.mockReturnValue(
      new URLSearchParams({
        client_id: "autogpt-local-executor",
        redirect_uri: "http://localhost:41899/callback",
        scope: "CONNECT_LOCAL_EXECUTOR",
        state: "state-1",
        code_challenge: "challenge",
      }),
    );
    server.use(
      getGetOauthGetOauthAppInfoMockHandler200({
        name: "AutoGPT Local Executor",
        scopes: ["CONNECT_LOCAL_EXECUTOR"],
        self_registered: false,
      }),
    );

    render(<AuthorizePage />);

    expect(
      await screen.findByText(
        "Connect a computer as your Local PC, so Otto can work in the folders you choose there",
      ),
    ).toBeDefined();
    expect(screen.queryByText(/search and fetch web pages/i)).toBeNull();
  });

  test("offers no way back to a redirect_uri the app did not register", async () => {
    openWith("https://evil.example/collect");
    server.use(getGetOauthGetOauthAppInfoMockHandler400());

    render(<AuthorizePage />);

    expect(await screen.findByText("Invalid Request")).toBeDefined();
    expect(
      screen.queryByRole("button", { name: /return to application|deny/i }),
    ).toBeNull();
    expect(window.location.href).toBe(PAGE);
  });

  test("denying sends the user only where the backend's denial points", async () => {
    let denial: unknown;
    const backendRedirect = `${REGISTERED}?error=access_denied&state=state-1`;
    openWith(REGISTERED);
    serveAppInfo();
    server.use(
      getPostOauthDenyAuthorizationMockHandler200(async ({ request }) => {
        denial = await request.json();
        return { redirect_url: backendRedirect };
      }),
    );

    render(<AuthorizePage />);
    fireEvent.click(await screen.findByRole("button", { name: "Deny" }));

    await waitFor(() => expect(window.location.href).toBe(backendRedirect));
    expect(denial).toEqual({
      client_id: "client-1",
      redirect_uri: REGISTERED,
      state: "state-1",
    });
  });

  test.each([429, 503])(
    "asks the user to try again shortly when app info answers %i",
    async (status) => {
      openWith(REGISTERED);
      server.use(
        http.get("/api/proxy/api/internal/oauth/app/*", () =>
          HttpResponse.json({ detail: "Try again shortly." }, { status }),
        ),
      );

      render(<AuthorizePage />);

      expect(await screen.findByText("Try Again Shortly")).toBeDefined();
      expect(screen.queryByText("Application Not Found")).toBeNull();
    },
  );

  test("stays on the page when the backend refuses the denial", async () => {
    openWith(REGISTERED);
    serveAppInfo();
    server.use(
      http.post("/api/proxy/api/internal/oauth/authorize/deny", () =>
        HttpResponse.json({ detail: "Invalid redirect_uri" }, { status: 400 }),
      ),
    );

    render(<AuthorizePage />);
    fireEvent.click(await screen.findByRole("button", { name: "Deny" }));

    expect(await screen.findByText("Invalid redirect_uri")).toBeDefined();
    expect(window.location.href).toBe(PAGE);
  });

  test("shows why returning to the app failed from the invalid-scopes screen", async () => {
    mockUseSearchParams.mockReturnValue(
      new URLSearchParams({
        client_id: "client-1",
        redirect_uri: REGISTERED,
        scope: "EXECUTE_GRAPH",
        state: "state-1",
        code_challenge: "challenge",
      }),
    );
    serveAppInfo();
    server.use(
      http.post("/api/proxy/api/internal/oauth/authorize/deny", () =>
        HttpResponse.json({ detail: "Invalid redirect_uri" }, { status: 400 }),
      ),
    );

    render(<AuthorizePage />);
    fireEvent.click(
      await screen.findByRole("button", { name: "Return to Application" }),
    );

    expect(await screen.findByText("Invalid redirect_uri")).toBeDefined();
    expect(window.location.href).toBe(PAGE);
  });

  test("encodes the client id in the app-info request", async () => {
    let requested: URL | undefined;
    openWith(REGISTERED, "client#1");
    server.use(
      getGetOauthGetOauthAppInfoMockHandler200(({ request }) => {
        requested = new URL(request.url);
        return {
          name: "Example App",
          scopes: ["IDENTITY"],
          self_registered: false,
        };
      }),
    );

    render(<AuthorizePage />);
    await screen.findByRole("button", { name: "Deny" });

    expect(requested?.pathname).toBe(
      "/api/proxy/api/internal/oauth/app/client%231",
    );
    expect(requested?.searchParams.get("redirect_uri")).toBe(REGISTERED);
  });

  test.each([
    "http://localhost:8765/callback",
    "https://localhost:8765/callback",
  ])(
    "warns that a self-registered app is unreviewed and sends the user back to this computer at %s",
    async (redirect) => {
      openWith(redirect);
      server.use(
        getGetOauthGetOauthAppInfoMockHandler200({
          name: "Totally Official",
          scopes: ["IDENTITY"],
          self_registered: true,
        }),
      );

      render(<AuthorizePage />);

      const notice = await screen.findByRole("alert");
      expect(notice.textContent).toContain("hasn't reviewed this app");
      expect(notice.textContent).toContain("from an app on this computer");
      expect(notice.textContent).toContain("localhost:8765");
    },
  );

  test.each([
    {
      redirect: "https://agents.example/oauth/callback",
      named: "agents.example",
      advice: "you trust",
    },
    {
      redirect: "cursor://anysphere.cursor-mcp/oauth/callback",
      named: "cursor://",
      advice: "app that opens",
    },
    {
      redirect: "CURSOR://anysphere.cursor-mcp/oauth/callback",
      named: "cursor://",
      advice: "app that opens",
    },
  ])(
    "warns that a self-registered app sends the user to $named",
    async ({ redirect, named, advice }) => {
      openWith(redirect);
      server.use(
        getGetOauthGetOauthAppInfoMockHandler200({
          name: "Totally Official",
          scopes: ["IDENTITY"],
          self_registered: true,
        }),
      );

      render(<AuthorizePage />);

      const notice = await screen.findByRole("alert");
      expect(notice.textContent).toContain("hasn't reviewed this app");
      expect(notice.textContent).toContain(named);
      expect(notice.textContent).toContain(advice);
      expect(notice.textContent).not.toContain("this computer");
    },
  );

  test.each([
    { host: "claude.ai", verified: true, badge: "Verified" },
    { host: "agents.example", verified: false, badge: "Not verified" },
  ])(
    "shows a client identified by a metadata document by its host, $badge",
    async ({ host, verified, badge }) => {
      openWith(`https://${host}/oauth/callback`);
      server.use(
        getGetOauthGetOauthAppInfoMockHandler200({
          name: "Agents",
          scopes: ["IDENTITY"],
          self_registered: true,
          client_host: host,
          verified,
        }),
      );

      render(<AuthorizePage />);

      expect(await screen.findByText(badge)).toBeDefined();
      expect(screen.getAllByText(host).length).toBeGreaterThan(0);
      // Only an unverified one carries the unreviewed warning.
      expect(screen.queryByRole("alert") === null).toBe(verified);
    },
  );

  test.each([
    {
      redirect: "http://localhost:3118/callback",
      warning: "Any program on this computer",
      named: "localhost:3118",
    },
    {
      redirect: "claude://oauth/callback",
      warning: "Any app on this device",
      named: "claude://",
    },
    {
      redirect: "https://localhost:3118/callback",
      warning: "Any program on this computer",
      named: "localhost:3118",
    },
  ])(
    "warns that any program here could claim a verified client signing in through $named",
    async ({ redirect, warning, named }) => {
      openWith(redirect);
      server.use(
        getGetOauthGetOauthAppInfoMockHandler200({
          name: "Claude Code",
          scopes: ["IDENTITY"],
          self_registered: true,
          client_host: "claude.ai",
          verified: true,
        }),
      );

      render(<AuthorizePage />);

      const notice = await screen.findByRole("alert");
      expect(notice.textContent).toContain(warning);
      expect(notice.textContent).toContain(named);
      expect(notice.textContent).not.toContain("hasn't reviewed");
    },
  );

  test("shows no warning for an app AutoGPT registered", async () => {
    openWith(REGISTERED);
    server.use(
      getGetOauthGetOauthAppInfoMockHandler200({
        name: "Example App",
        scopes: ["IDENTITY"],
        self_registered: false,
      }),
    );

    render(<AuthorizePage />);
    await screen.findByRole("button", { name: "Authorize" });

    expect(screen.queryByRole("alert")).toBeNull();
  });
});
