import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";

import {
  getGetOauthGetOauthAppInfoMockHandler200,
  getGetOauthGetOauthAppInfoMockHandler400,
  getPostOauthAuthorizeMockHandler200,
  getPostOauthDenyAuthorizationMockHandler200,
} from "@/app/api/__generated__/endpoints/oauth/oauth.msw";
import { getAuthDeepLink } from "@/lib/auth-redirect";
import { auth } from "@/lib/auth/auth";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import {
  ImpersonationState,
  setImpersonationViewer,
} from "@/lib/impersonation";
import { server } from "@/mocks/mock-server";
import {
  cleanup,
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

// A test that holds a request open says here how to let it finish, so one
// that fails early still leaves nothing waiting, and nothing that writes to
// the address after the real one is back.
const heldRequests: (() => Promise<void>)[] = [];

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

afterEach(async () => {
  cleanup();
  for (const finish of heldRequests.splice(0)) await finish();
  Object.defineProperty(window, "location", realLocation);
});

const THIS_COMPUTER = "http://localhost:41899/callback";

function openFromThisComputer(
  changes: { redirect_uri?: string; scope?: string } = {},
) {
  mockUseSearchParams.mockReturnValue(
    new URLSearchParams({
      client_id: "autogpt-local-executor",
      redirect_uri: THIS_COMPUTER,
      scope: "CONNECT_LOCAL_EXECUTOR",
      state: "state-1",
      code_challenge: "challenge",
      ...changes,
    }),
  );
}

function serveAutoGPTsOwnApp(scopes = ["CONNECT_LOCAL_EXECUTOR"]) {
  server.use(
    getGetOauthGetOauthAppInfoMockHandler200({
      name: "Registered Under Some Name",
      description: "Whatever the row says",
      scopes,
      self_registered: false,
      local_pc: true,
    }),
  );
}

describe("AuthorizePage, for AutoGPT's own app on a computer", () => {
  afterEach(() => {
    useAuthStore.setState({ user: null });
    ImpersonationState.clear();
    setImpersonationViewer(null);
  });

  test("asks about this computer under AutoGPT's logo, and names no application", async () => {
    openFromThisComputer();
    serveAutoGPTsOwnApp();

    render(<AuthorizePage />);

    expect(
      await screen.findByRole("heading", {
        name: "AutoGPT wants to use this computer",
      }),
    ).toBeDefined();
    expect(
      screen.getByRole("heading", { name: "Connect This Computer" }),
    ).toBeDefined();
    expect(screen.getByLabelText("AutoGPT")).toBeDefined();
    expect(
      screen.getByText(
        "The AutoGPT app on this computer is asking to connect it to your account.",
      ),
    ).toBeDefined();
    // What connecting allows is said in full, the screen first.
    expect(
      screen.getByText("While Otto is working for you, AutoGPT can:"),
    ).toBeDefined();
    expect(
      screen.getAllByRole("listitem").map((item) => item.textContent),
    ).toEqual([
      "See your screen and control the mouse and keyboard",
      "Read and change files in the folders you choose",
      "Run commands",
    ]);
    expect(
      screen.getByText(
        "You can turn computer use and commands off from AutoGPT's icon on this computer.",
      ),
    ).toBeDefined();
    expect(
      screen.getByText(
        "Only continue if you just chose Sign in from AutoGPT on this computer. To disconnect it later, sign out there.",
      ),
    ).toBeDefined();
    expect(
      screen.getByRole("button", { name: "Connect this computer" }),
    ).toBeDefined();
    expect(screen.getByRole("button", { name: "Cancel" })).toBeDefined();
    // Nothing of the page a third party's app gets, the row's name included.
    expect(screen.queryByText("Authorize Application")).toBeNull();
    expect(screen.queryByText("Registered Under Some Name")).toBeNull();
    expect(screen.queryByText("Whatever the row says")).toBeNull();
    expect(screen.queryByRole("button", { name: "Authorize" })).toBeNull();
    expect(screen.queryByRole("button", { name: "Deny" })).toBeNull();
    expect(screen.queryByText(/executor|application/i)).toBeNull();
  });

  test("says which account the computer would be connected to", async () => {
    useAuthStore.setState({
      user: { email: "person@example.com" } as never,
    });
    openFromThisComputer();
    serveAutoGPTsOwnApp();

    render(<AuthorizePage />);

    expect(
      await screen.findByText(
        "The AutoGPT app on this computer is asking to connect it to your account, person@example.com.",
      ),
    ).toBeDefined();
  });

  test("names no account while an admin is acting as someone else", async () => {
    useAuthStore.setState({
      user: { id: "admin-1", email: "admin@example.com" } as never,
    });
    setImpersonationViewer({ id: "admin-1", role: "admin" });
    ImpersonationState.set("someone-elses-user-id", "admin-1");
    openFromThisComputer();
    serveAutoGPTsOwnApp();

    render(<AuthorizePage />);

    expect(
      await screen.findByText(
        "The AutoGPT app on this computer is asking to connect it to your account.",
      ),
    ).toBeDefined();
    expect(screen.queryByText(/admin@example\.com/)).toBeNull();
  });

  test("cancelling does not say the computer is being connected", async () => {
    let letDenialAnswer = () => {};
    const denialHeld = new Promise<void>((resolve) => {
      letDenialAnswer = resolve;
    });
    let denialAsked = false;
    heldRequests.push(async () => {
      letDenialAnswer();
      if (!denialAsked) return;
      await waitFor(() =>
        expect(window.location.href).toContain("error=access_denied"),
      );
    });
    openFromThisComputer();
    serveAutoGPTsOwnApp();
    server.use(
      getPostOauthDenyAuthorizationMockHandler200(async () => {
        denialAsked = true;
        await denialHeld;
        return { redirect_url: `${THIS_COMPUTER}?error=access_denied` };
      }),
    );

    render(<AuthorizePage />);
    fireEvent.click(await screen.findByRole("button", { name: "Cancel" }));

    await waitFor(() =>
      expect(
        screen
          .getByRole("button", { name: "Connect this computer" })
          .hasAttribute("disabled"),
      ).toBe(true),
    );
    expect(screen.queryByText("Connecting…")).toBeNull();
    letDenialAnswer();
    await waitFor(() =>
      expect(window.location.href).toContain("error=access_denied"),
    );
  });

  test("connecting approves exactly what was asked, and goes where the backend points", async () => {
    let approval: unknown;
    const backendRedirect = `${THIS_COMPUTER}?code=code-1&state=state-1`;
    openFromThisComputer();
    serveAutoGPTsOwnApp();
    server.use(
      getPostOauthAuthorizeMockHandler200(async ({ request }) => {
        approval = await request.json();
        return { redirect_url: backendRedirect };
      }),
    );

    render(<AuthorizePage />);
    fireEvent.click(
      await screen.findByRole("button", { name: "Connect this computer" }),
    );

    await waitFor(() => expect(window.location.href).toBe(backendRedirect));
    expect(approval).toEqual({
      client_id: "autogpt-local-executor",
      redirect_uri: THIS_COMPUTER,
      scopes: ["CONNECT_LOCAL_EXECUTOR"],
      state: "state-1",
      response_type: "code",
      code_challenge: "challenge",
      code_challenge_method: "S256",
    });
  });

  test("cancelling goes only where the backend's denial points", async () => {
    let denial: unknown;
    const backendRedirect = `${THIS_COMPUTER}?error=access_denied&state=state-1`;
    openFromThisComputer();
    serveAutoGPTsOwnApp();
    server.use(
      getPostOauthDenyAuthorizationMockHandler200(async ({ request }) => {
        denial = await request.json();
        return { redirect_url: backendRedirect };
      }),
    );

    render(<AuthorizePage />);
    fireEvent.click(await screen.findByRole("button", { name: "Cancel" }));

    await waitFor(() => expect(window.location.href).toBe(backendRedirect));
    expect(denial).toEqual({
      client_id: "autogpt-local-executor",
      redirect_uri: THIS_COMPUTER,
      state: "state-1",
    });
  });

  test("says why when connecting is refused, and stays on the page", async () => {
    openFromThisComputer();
    serveAutoGPTsOwnApp();
    server.use(
      http.post("/api/proxy/api/oauth/authorize", () =>
        HttpResponse.json(
          { detail: "Local PC isn't available for this account yet." },
          { status: 403 },
        ),
      ),
    );

    render(<AuthorizePage />);
    fireEvent.click(
      await screen.findByRole("button", { name: "Connect this computer" }),
    );

    expect(
      await screen.findByText(/isn't available for this account yet/),
    ).toBeDefined();
    expect(window.location.href).toBe(PAGE);
    expect(
      screen.getByRole("button", { name: "Connect this computer" }),
    ).toBeDefined();
  });

  // The page's words are about this computer and that one connection, so it
  // is shown only where both are true of the request.
  test.each([
    {
      why: "the request asks for more than the connection",
      open: { scope: "CONNECT_LOCAL_EXECUTOR READ_GRAPH" },
      scopes: ["CONNECT_LOCAL_EXECUTOR", "READ_GRAPH"],
    },
    {
      why: "the request asks for something else",
      open: { scope: "READ_GRAPH" },
      scopes: ["CONNECT_LOCAL_EXECUTOR", "READ_GRAPH"],
    },
    {
      why: "the browser would be sent to a website",
      open: { redirect_uri: "https://elsewhere.example/callback" },
      scopes: ["CONNECT_LOCAL_EXECUTOR"],
    },
    {
      why: "the browser would be sent to another computer",
      open: { redirect_uri: "http://192.168.1.20:41899/callback" },
      scopes: ["CONNECT_LOCAL_EXECUTOR"],
    },
    {
      why: "the browser would be sent to another app's link",
      open: { redirect_uri: "someapp://callback" },
      scopes: ["CONNECT_LOCAL_EXECUTOR"],
    },
  ])(
    "shows the page that names the application when $why",
    async ({ open, scopes }) => {
      openFromThisComputer(open);
      serveAutoGPTsOwnApp(scopes);

      render(<AuthorizePage />);

      expect(await screen.findByText("Authorize Application")).toBeDefined();
      expect(screen.getByText("Registered Under Some Name")).toBeDefined();
      expect(screen.getByRole("button", { name: "Authorize" })).toBeDefined();
      expect(
        screen.queryByText("AutoGPT wants to use this computer"),
      ).toBeNull();
    },
  );

  test("an app the backend does not call its own gets the page that names it", async () => {
    openFromThisComputer();
    server.use(
      getGetOauthGetOauthAppInfoMockHandler200({
        name: "AutoGPT Local PC Connection",
        scopes: ["CONNECT_LOCAL_EXECUTOR"],
        self_registered: false,
        local_pc: false,
      }),
    );

    render(<AuthorizePage />);

    expect(await screen.findByText("Authorize Application")).toBeDefined();
    expect(screen.getByText("AutoGPT Local PC Connection")).toBeDefined();
    expect(screen.queryByText("AutoGPT wants to use this computer")).toBeNull();
  });
});

describe("AuthorizePage, naming the account an app gets", () => {
  afterEach(() => {
    useAuthStore.setState({ user: null });
    ImpersonationState.clear();
    setImpersonationViewer(null);
  });

  test("says which account is signed in, below the approval buttons", async () => {
    useAuthStore.setState({
      user: { id: "user-1", email: "person@example.com" } as never,
    });
    openWith(REGISTERED);
    serveAppInfo();

    render(<AuthorizePage />);

    const signedInAs = await screen.findByText("Signed in as");
    expect(signedInAs.textContent).toBe("Signed in as person@example.com");
    expect(
      screen
        .getByRole("button", { name: "Deny" })
        .compareDocumentPosition(signedInAs) & Node.DOCUMENT_POSITION_FOLLOWING,
    ).toBeTruthy();
    expect(
      screen.getByRole("button", { name: "Not you? Log out" }),
    ).toBeDefined();
  });

  test("names no account while an admin is acting as someone else", async () => {
    useAuthStore.setState({
      user: { id: "admin-1", email: "admin@example.com" } as never,
    });
    setImpersonationViewer({ id: "admin-1", role: "admin" });
    ImpersonationState.set("someone-elses-user-id", "admin-1");
    openWith(REGISTERED);
    serveAppInfo();

    render(<AuthorizePage />);
    await screen.findByRole("button", { name: "Authorize" });

    expect(screen.queryByText("Signed in as")).toBeNull();
    expect(screen.queryByText(/admin@example\.com/)).toBeNull();
    expect(
      screen.queryByRole("button", { name: "Not you? Log out" }),
    ).toBeNull();
  });

  test("logging out signs out, and signing in comes back to this same request", async () => {
    // Everything the app put in the address, including what the page itself
    // never reads.
    const query =
      "response_type=code&client_id=client-1&redirect_uri=https%3A%2F%2Fapp.example.com%2Fcallback&scope=IDENTITY&state=state-1&code_challenge=challenge&code_challenge_method=S256&resource=https%3A%2F%2Fmcp.example%2Fmcp";
    const approvalPath = `/auth/authorize?${query}`;
    const approvals: unknown[] = [];
    useAuthStore.setState({
      user: { id: "user-1", email: "person@example.com" } as never,
    });
    mockUseSearchParams.mockReturnValue(new URLSearchParams(query));
    Object.defineProperty(window, "location", {
      configurable: true,
      value: {
        href: `http://localhost${approvalPath}`,
        pathname: "/auth/authorize",
        search: `?${query}`,
      },
    });
    serveAppInfo();
    server.use(
      getPostOauthAuthorizeMockHandler200(async ({ request }) => {
        approvals.push(await request.json());
        return { redirect_url: `${REGISTERED}?code=code-1&state=state-1` };
      }),
    );

    render(<AuthorizePage />);
    fireEvent.click(
      await screen.findByRole("button", { name: "Not you? Log out" }),
    );

    await waitFor(() => expect(window.location.href).toMatch(/^\/login\?/));
    const next = new URL(
      window.location.href,
      "http://localhost",
    ).searchParams.get("next");
    expect(next).toBe(approvalPath);
    // What the sign-in page goes on to once the person has signed in.
    expect(getAuthDeepLink(next)).toBe(approvalPath);
    expect(auth.api.signOut).toHaveBeenCalled();
    expect(useAuthStore.getState().user).toBeNull();
    expect(approvals).toEqual([]);
  });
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
        name: "AutoGPT Local PC Connection",
        scopes: ["CONNECT_LOCAL_EXECUTOR"],
        self_registered: false,
        local_pc: false,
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
        http.get("/api/proxy/api/oauth/app/*", () =>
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
      http.post("/api/proxy/api/oauth/authorize/deny", () =>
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
      http.post("/api/proxy/api/oauth/authorize/deny", () =>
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

    expect(requested?.pathname).toBe("/api/proxy/api/oauth/app/client%231");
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

  test.each([
    { host: "claude.ai", logo: "claude.png" },
    { host: "chatgpt.com", logo: "openai.png" },
    { host: "auth.chatgpt.com", logo: "openai.png" },
  ])("shows the logo of a verified client on $host", async ({ host, logo }) => {
    openWith(`https://${host}/oauth/callback`);
    server.use(
      getGetOauthGetOauthAppInfoMockHandler200({
        name: "Agents",
        scopes: ["IDENTITY"],
        self_registered: true,
        client_host: host,
        verified: true,
        logo_url: null,
      }),
    );

    render(<AuthorizePage />);

    const image = await screen.findByRole("img", { name: "Agents logo" });
    expect(decodeURIComponent(image.getAttribute("src") ?? "")).toContain(
      `/integrations/${logo}`,
    );
  });

  test.each([
    { why: "is not verified", host: "claude.ai", verified: false },
    { why: "only ends like one", host: "notclaude.ai", verified: true },
    { why: "has no logo here", host: "agents.example", verified: true },
  ])(
    "gives no known logo to a client whose host $why",
    async ({ host, verified }) => {
      openWith(`https://${host}/oauth/callback`);
      server.use(
        getGetOauthGetOauthAppInfoMockHandler200({
          name: "Claude",
          scopes: ["IDENTITY"],
          self_registered: true,
          client_host: host,
          verified,
          logo_url: null,
        }),
      );

      render(<AuthorizePage />);
      await screen.findByRole("button", { name: "Authorize" });

      expect(screen.queryByRole("img", { name: "Claude logo" })).toBeNull();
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
