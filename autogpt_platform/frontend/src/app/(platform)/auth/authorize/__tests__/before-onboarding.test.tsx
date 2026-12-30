import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";

import {
  getGetOauthGetOauthAppInfoMockHandler200,
  getPostOauthAuthorizeMockHandler200,
} from "@/app/api/__generated__/endpoints/oauth/oauth.msw";
import { getGetV1CheckIfOnboardingIsCompletedMockHandler200 } from "@/app/api/__generated__/endpoints/onboarding/onboarding.msw";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import { server } from "@/mocks/mock-server";
import {
  cleanup,
  fireEvent,
  render,
  screen,
  waitFor,
} from "@/tests/integrations/test-utils";
import AuthorizePage from "../page";

// SECRT-3983: a person who signs up from an app's approval page comes back to
// it with onboarding still to do. Every other page sends such an account to
// the wizard, which ends at Home, and the app that opened the page waits for
// an answer that never comes. The page is rendered here as the app renders
// it: inside the real onboarding provider.

const router = vi.hoisted(() => ({
  back: vi.fn(),
  forward: vi.fn(),
  prefetch: vi.fn(),
  push: vi.fn(),
  refresh: vi.fn(),
  replace: vi.fn(),
}));
const address = vi.hoisted(() => ({ query: "" }));

vi.mock("next/navigation", () => ({
  usePathname: () => "/auth/authorize",
  useRouter: () => router,
  useSearchParams: () => new URLSearchParams(address.query),
}));

// What a program setting up a computer opens.
const APPROVAL_QUERY =
  "response_type=code&client_id=autogpt-local-executor&redirect_uri=http%3A%2F%2Flocalhost%3A41899%2Fcallback&scope=CONNECT_LOCAL_EXECUTOR&code_challenge=E9Melhoa2OwvFrEMTJguCHaoeK1t8URWbuGJSstw-cM&code_challenge_method=S256&state=af0ifjsldkj";
const PAGE = `http://localhost/auth/authorize?${APPROVAL_QUERY}`;
const realLocation = Object.getOwnPropertyDescriptor(window, "location")!;

// Whether the account has finished onboarding, and how often the page asked.
function serveOnboarding(isCompleted: boolean) {
  const asked = { times: 0 };
  server.use(
    getGetV1CheckIfOnboardingIsCompletedMockHandler200(() => {
      asked.times += 1;
      return { is_completed: isCompleted };
    }),
  );
  return asked;
}

function serveAutoGPTsOwnApp() {
  server.use(
    getGetOauthGetOauthAppInfoMockHandler200({
      name: "AutoGPT on a computer",
      scopes: ["CONNECT_LOCAL_EXECUTOR"],
      self_registered: false,
      local_pc: true,
    }),
  );
}

beforeEach(() => {
  vi.clearAllMocks();
  address.query = APPROVAL_QUERY;
  Object.defineProperty(window, "location", {
    configurable: true,
    value: { href: PAGE, search: `?${APPROVAL_QUERY}` },
  });
  // Signed in, as after a sign-up that came back to this address.
  useAuthStore.setState({
    user: { id: "new-account", email: "new@example.com" } as never,
    hasLoadedUser: true,
    isUserLoading: false,
  });
});

afterEach(() => {
  cleanup();
  // The real provider starts the store, which listens on the window and
  // keeps retry timers: unmounting the page takes neither down.
  useAuthStore.getState().cleanup();
  useAuthStore.setState({ user: null, hasLoadedUser: false });
  Object.defineProperty(window, "location", realLocation);
});

describe("An app's approval page, for an account with onboarding still to do", () => {
  test("asks for the approval and does not leave for the wizard", async () => {
    const onboarding = serveOnboarding(false);
    serveAutoGPTsOwnApp();

    render(<AuthorizePage />);

    // The app's details are fetched after the page mounts; a check of
    // onboarding, which is what sends an account to the wizard, would have
    // gone out at the mount itself.
    expect(
      await screen.findByRole("button", { name: "Connect this computer" }),
    ).toBeDefined();
    expect(onboarding.times).toBe(0);
    expect(router.replace).not.toHaveBeenCalled();
    expect(router.push).not.toHaveBeenCalled();
  });

  test("approving sends the app's own request on, unchanged", async () => {
    serveOnboarding(false);
    serveAutoGPTsOwnApp();
    const approved: unknown[] = [];
    server.use(
      getPostOauthAuthorizeMockHandler200(async ({ request }) => {
        approved.push(await request.json());
        return {
          redirect_url: "http://localhost:41899/callback?code=c&state=s",
        };
      }),
    );

    render(<AuthorizePage />);
    fireEvent.click(
      await screen.findByRole("button", { name: "Connect this computer" }),
    );

    await waitFor(() =>
      expect(window.location.href).toBe(
        "http://localhost:41899/callback?code=c&state=s",
      ),
    );
    expect(approved).toEqual([
      {
        client_id: "autogpt-local-executor",
        redirect_uri: "http://localhost:41899/callback",
        scopes: ["CONNECT_LOCAL_EXECUTOR"],
        state: "af0ifjsldkj",
        response_type: "code",
        code_challenge: "E9Melhoa2OwvFrEMTJguCHaoeK1t8URWbuGJSstw-cM",
        code_challenge_method: "S256",
      },
    ]);
    expect(router.replace).not.toHaveBeenCalled();
  });

  test("an account that finished onboarding is asked the same way", async () => {
    serveOnboarding(true);
    serveAutoGPTsOwnApp();

    render(<AuthorizePage />);

    expect(
      await screen.findByRole("button", { name: "Connect this computer" }),
    ).toBeDefined();
    expect(router.replace).not.toHaveBeenCalled();
  });
});
