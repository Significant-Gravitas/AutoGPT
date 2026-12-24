import { beforeEach, describe, expect, test, vi } from "vitest";
import { http, HttpResponse } from "msw";

import {
  getGetOauthGetOauthAppInfoMockHandler200,
  getGetOauthGetOauthAppInfoMockHandler400,
} from "@/app/api/__generated__/endpoints/oauth/oauth.msw";
import { server } from "@/mocks/mock-server";
import {
  fireEvent,
  render,
  screen,
  waitFor,
} from "@/tests/integrations/test-utils";
import IntegrationSetupWizardPage from "../page";

const mockUseSearchParams = vi.hoisted(() => vi.fn());

vi.mock("next/navigation", () => ({
  usePathname: () => "/auth/integrations/setup-wizard",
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

// The real credential picker needs the integrations API; this stand-in
// connects a provider so Continue can be reached.
vi.mock("@/components/contextual/CredentialsInput/CredentialsInput", () => ({
  CredentialsInput: ({
    onSelectCredentials,
  }: {
    onSelectCredentials: (credential: { id: string }) => void;
  }) => (
    <button type="button" onClick={() => onSelectCredentials({ id: "cred-1" })}>
      connect
    </button>
  ),
}));

const PAGE = "http://localhost/auth/integrations/setup-wizard";
const REGISTERED = "https://app.example.com/callback";

function openWith(params: Record<string, string>) {
  mockUseSearchParams.mockReturnValue(
    new URLSearchParams({
      client_id: "client-1",
      providers: btoa("{}"),
      redirect_uri: REGISTERED,
      state: "state-1",
      ...params,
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

describe("IntegrationSetupWizardPage", () => {
  test("needs a client_id to check the redirect_uri against", () => {
    mockUseSearchParams.mockReturnValue(
      new URLSearchParams({
        providers: btoa("[]"),
        redirect_uri: REGISTERED,
      }),
    );

    render(<IntegrationSetupWizardPage />);

    expect(
      screen.getByText("Missing required parameters: client_id"),
    ).toBeDefined();
  });

  test("offers no way back to a redirect_uri the app did not register", async () => {
    openWith({ redirect_uri: "https://evil.example/collect" });
    server.use(getGetOauthGetOauthAppInfoMockHandler400());

    render(<IntegrationSetupWizardPage />);

    expect(await screen.findByText("Invalid Request")).toBeDefined();
    expect(screen.queryByRole("button", { name: "Cancel" })).toBeNull();
    expect(window.location.href).toBe(PAGE);
  });

  test.each([429, 503])(
    "asks the user to try again shortly when app info answers %i",
    async (status) => {
      openWith({});
      let asked = 0;
      server.use(
        http.get("/api/proxy/api/oauth/app/*", () => {
          asked += 1;
          return HttpResponse.json(
            { detail: "Try again shortly." },
            { status },
          );
        }),
      );

      render(<IntegrationSetupWizardPage />);

      expect(await screen.findByText("Try Again Shortly")).toBeDefined();
      expect(asked).toBe(1);
      fireEvent.click(screen.getByRole("button", { name: "Try Again" }));
      await waitFor(() => expect(asked).toBe(2));
      expect(screen.queryByText("Invalid Request")).toBeNull();
      expect(
        screen.queryByText(
          "Please contact the administrator of the app that sent you here.",
        ),
      ).toBeNull();
    },
  );

  test("cancelling returns the user to the redirect_uri the backend accepted", async () => {
    let requested: URL | undefined;
    openWith({});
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

    render(<IntegrationSetupWizardPage />);
    fireEvent.click(await screen.findByRole("button", { name: "Cancel" }));

    expect(requested?.searchParams.get("redirect_uri")).toBe(REGISTERED);
    const sentTo = new URL(window.location.href);
    expect(`${sentTo.origin}${sentTo.pathname}`).toBe(REGISTERED);
    expect(sentTo.searchParams.get("error")).toBe("user_cancelled");
    expect(sentTo.searchParams.get("state")).toBe("state-1");
  });

  test.each([
    { redirect: "http://localhost:8765/callback", named: "localhost:8765" },
    {
      redirect: "https://agents.example/oauth/callback",
      named: "agents.example",
    },
  ])(
    "warns about a self-registered app sending the user to $named without naming a button or a grant the wizard lacks",
    async ({ redirect, named }) => {
      openWith({
        providers: btoa(JSON.stringify([{ provider: "github" }])),
        redirect_uri: redirect,
      });
      server.use(
        getGetOauthGetOauthAppInfoMockHandler200({
          name: "Totally Official",
          scopes: ["IDENTITY"],
          self_registered: true,
        }),
      );

      render(<IntegrationSetupWizardPage />);

      const notice = await screen.findByRole("alert");
      expect(notice.textContent).toContain("hasn't reviewed this app");
      expect(notice.textContent).toContain(named);
      expect(notice.textContent).not.toContain("Authorize");
      expect(notice.textContent).not.toContain("sign-in");
      expect(notice.textContent).not.toContain("gets this access");
    },
  );

  test("asks the person to have started a verified web client's request themselves", async () => {
    openWith({
      providers: btoa(JSON.stringify([{ provider: "github" }])),
      redirect_uri: "https://claude.ai/api/mcp/auth_callback",
    });
    server.use(
      getGetOauthGetOauthAppInfoMockHandler200({
        name: "Claude",
        scopes: ["IDENTITY"],
        self_registered: true,
        client_host: "claude.ai",
        verified: true,
      }),
    );

    render(<IntegrationSetupWizardPage />);

    expect(
      await screen.findByText(
        "Only continue if you just started this from Claude (claude.ai). If someone sent you this link, choose Cancel.",
      ),
    ).toBeDefined();
    expect(screen.queryByRole("alert")).toBeNull();
  });

  test.each([
    { redirect: "http://localhost:3118/callback" },
    { redirect: "https://localhost:3118/callback" },
  ])(
    "warns that any program here could claim a verified client sending the user to $redirect",
    async ({ redirect }) => {
      openWith({
        providers: btoa(JSON.stringify([{ provider: "github" }])),
        redirect_uri: redirect,
      });
      server.use(
        getGetOauthGetOauthAppInfoMockHandler200({
          name: "Claude Code",
          scopes: ["IDENTITY"],
          self_registered: true,
          client_host: "claude.ai",
          verified: true,
        }),
      );

      render(<IntegrationSetupWizardPage />);

      const notice = await screen.findByRole("alert");
      expect(notice.textContent).toContain("Any program on this computer");
    },
  );

  test("gives no warning for a verified client sending the user to its website", async () => {
    openWith({
      providers: btoa(JSON.stringify([{ provider: "github" }])),
      redirect_uri: "https://claude.ai/oauth/callback",
    });
    server.use(
      getGetOauthGetOauthAppInfoMockHandler200({
        name: "Claude",
        scopes: ["IDENTITY"],
        self_registered: true,
        client_host: "claude.ai",
        verified: true,
      }),
    );

    render(<IntegrationSetupWizardPage />);

    await screen.findByRole("button", { name: "Cancel" });
    expect(screen.queryByRole("alert")).toBeNull();
  });

  test("encodes the client id in the app-info request", async () => {
    let requested: URL | undefined;
    openWith({ client_id: "client?1" });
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

    render(<IntegrationSetupWizardPage />);
    await screen.findByRole("button", { name: "Cancel" });

    expect(requested?.pathname).toBe("/api/proxy/api/oauth/app/client%3F1");
    expect(requested?.searchParams.get("redirect_uri")).toBe(REGISTERED);
  });

  test("continuing returns the user to the accepted redirect_uri, once", async () => {
    const sentTo = recordNavigations();
    openWith({ providers: btoa(JSON.stringify([{ provider: "github" }])) });
    server.use(
      getGetOauthGetOauthAppInfoMockHandler200({
        name: "Example App",
        scopes: ["IDENTITY"],
        self_registered: false,
      }),
    );

    render(<IntegrationSetupWizardPage />);
    fireEvent.click(await screen.findByRole("button", { name: "connect" }));
    const continueButton = screen.getByRole("button", { name: "Continue" });
    fireEvent.click(continueButton);
    fireEvent.click(continueButton);

    expect(sentTo).toEqual([`${REGISTERED}?success=true&state=state-1`]);
  });

  test("a second Cancel does not send the user anywhere again", async () => {
    const sentTo = recordNavigations();
    openWith({});
    server.use(
      getGetOauthGetOauthAppInfoMockHandler200({
        name: "Example App",
        scopes: ["IDENTITY"],
        self_registered: false,
      }),
    );

    render(<IntegrationSetupWizardPage />);
    const cancel = await screen.findByRole("button", { name: "Cancel" });
    fireEvent.click(cancel);
    fireEvent.click(cancel);

    expect(sentTo).toHaveLength(1);
  });
});

function recordNavigations() {
  const sentTo: string[] = [];
  Object.defineProperty(window, "location", {
    configurable: true,
    value: {
      get href() {
        return PAGE;
      },
      set href(url: string) {
        sentTo.push(url);
      },
    },
  });
  return sentTo;
}
