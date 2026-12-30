import type { ReactNode } from "react";
import { NextRequest } from "next/server";
import {
  fireEvent,
  render,
  screen,
  waitFor,
} from "@/tests/integrations/test-utils";
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import { authMiddleware } from "@/lib/auth/middleware";
import LoginPage from "../page";

// SECRT-3983: an app opens its approval page in a browser that isn't signed
// in. Whichever way the person then logs in, the browser has to be sent back
// to that address with its whole query: the app checks `state` and
// `code_challenge` when the answer reaches it.

const mockLoginAction = vi.hoisted(() => vi.fn());
const navigation = vi.hoisted(() => ({
  searchParams: new URLSearchParams(),
}));

vi.mock("next/navigation", () => ({
  useRouter: () => ({ replace: vi.fn(), push: vi.fn(), refresh: vi.fn() }),
  useSearchParams: () => navigation.searchParams,
  usePathname: () => "/login",
}));

vi.mock("@/providers/onboarding/onboarding-provider", () => ({
  default: ({ children }: { children: ReactNode }) => <>{children}</>,
}));

vi.mock("@/lib/auth/hooks/useAuth", () => ({
  useAuth: () => ({ user: null, isUserLoading: false, isLoggedIn: false }),
}));

vi.mock("../actions", () => ({
  login: mockLoginAction,
}));

vi.mock("@/components/molecules/Toast/use-toast", async (importOriginal) => ({
  ...(await importOriginal<object>()),
  useToast: () => ({ toasts: [], toast: vi.fn(), dismiss: vi.fn() }),
}));

const SITE = "http://localhost:3000";
// What a program setting up a computer opens.
const APPROVAL =
  "/auth/authorize?response_type=code&client_id=autogpt-local-executor&redirect_uri=http%3A%2F%2Flocalhost%3A41899%2Fcallback&scope=CONNECT_LOCAL_EXECUTOR&code_challenge=E9Melhoa2OwvFrEMTJguCHaoeK1t8URWbuGJSstw-cM&code_challenge_method=S256&state=af0ifjsldkj";
const EMAIL = "someone@example.com";
const PASSWORD = "hunter2-password";

const originalLocation = window.location;
let pageLocation = { origin: SITE, href: `${SITE}/login` };

// Signed out, the approval address is answered with the login page's.
async function loginAddressFor(address: string) {
  const response = await authMiddleware(new NextRequest(`${SITE}${address}`));
  const location = response.headers.get("location");
  if (!location) throw new Error("the approval address was not redirected");
  return new URL(location, SITE);
}

async function openLoginFromApproval() {
  const login = await loginAddressFor(APPROVAL);
  navigation.searchParams = login.searchParams;
  render(<LoginPage />);
  return login;
}

function submitLoginForm() {
  fireEvent.change(screen.getByLabelText("Email"), {
    target: { value: EMAIL },
  });
  fireEvent.change(screen.getByLabelText("Password", { selector: "input" }), {
    target: { value: PASSWORD },
  });
  fireEvent.click(screen.getByRole("button", { name: "Log in" }));
}

// What the page asks the provider route to come back to.
async function providerRequest(button: string) {
  const fetchSpy = vi
    .spyOn(globalThis, "fetch")
    .mockImplementation(async () => new Response(JSON.stringify({})));
  fireEvent.click(await screen.findByRole("button", { name: button }));
  await waitFor(() =>
    expect(fetchSpy).toHaveBeenCalledWith(
      "/api/auth/login/with-provider",
      expect.anything(),
    ),
  );
  const [, init] = fetchSpy.mock.calls.find(
    ([input]) => input === "/api/auth/login/with-provider",
  )!;
  return JSON.parse(String(init?.body)) as {
    provider: string;
    redirectTo: string;
  };
}

describe("Logging in from an app's approval page", () => {
  beforeEach(() => {
    mockLoginAction.mockReset();
    vi.stubEnv("NEXT_PUBLIC_BEHAVE_AS", "CLOUD");
    vi.stubEnv("NEXT_PUBLIC_AUTH_MICROSOFT_ENABLED", "true");
    pageLocation = { origin: SITE, href: `${SITE}/login` };
    Object.defineProperty(window, "location", {
      configurable: true,
      writable: true,
      value: pageLocation,
    });
  });

  afterEach(() => {
    Object.defineProperty(window, "location", {
      configurable: true,
      writable: true,
      value: originalLocation,
    });
    vi.unstubAllEnvs();
    vi.restoreAllMocks();
  });

  test("the login page is reached with the whole approval address", async () => {
    const login = await loginAddressFor(APPROVAL);

    expect(login.origin).toBe(SITE);
    expect(login.pathname).toBe("/login");
    expect([...login.searchParams.keys()]).toEqual(["next"]);
    expect(login.searchParams.get("next")).toBe(APPROVAL);
  });

  test.each([
    ["an account that finished onboarding", "/home"],
    ["an account that has onboarding to do", "/onboarding"],
  ])(
    "email and password send the browser back to it, for %s",
    async (_account, serversChoice) => {
      mockLoginAction.mockResolvedValue({ success: true, next: serversChoice });
      await openLoginFromApproval();

      submitLoginForm();

      await waitFor(() => expect(pageLocation.href).toBe(APPROVAL));
      // The address also goes into the link emailed to an unverified account.
      expect(mockLoginAction).toHaveBeenCalledWith(EMAIL, PASSWORD, APPROVAL);
    },
  );

  test("Continue with Google asks to come back by way of it", async () => {
    await openLoginFromApproval();

    const { provider, redirectTo } = await providerRequest(
      "Continue with Google",
    );

    expect(provider).toBe("google");
    const callback = new URL(redirectTo);
    expect(callback.origin).toBe(SITE);
    expect(callback.pathname).toBe("/auth/callback");
    expect([...callback.searchParams.keys()]).toEqual(["next"]);
    expect(callback.searchParams.get("next")).toBe(APPROVAL);
  });

  test("Continue with Microsoft asks to come back by way of it", async () => {
    await openLoginFromApproval();

    const { provider, redirectTo } = await providerRequest(
      "Continue with Microsoft",
    );

    expect(provider).toBe("microsoft");
    const callback = new URL(redirectTo);
    expect(callback.pathname).toBe("/auth/callback");
    expect([...callback.searchParams.keys()]).toEqual(["provider", "next"]);
    expect(callback.searchParams.get("next")).toBe(APPROVAL);
  });

  test("an account that must verify its email first is told so, and keeps the address", async () => {
    mockLoginAction.mockResolvedValue({
      success: false,
      error: "email_not_verified",
      email: EMAIL,
    });
    await openLoginFromApproval();

    submitLoginForm();

    expect(
      await screen.findByRole("heading", {
        name: "Verify your email to log in",
      }),
    ).toBeDefined();
    expect(mockLoginAction).toHaveBeenCalledWith(EMAIL, PASSWORD, APPROVAL);
    expect(pageLocation.href).toBe(`${SITE}/login`);
  });

  test("the Sign up link carries it to the signup page", async () => {
    await openLoginFromApproval();

    const href = screen
      .getByRole("link", { name: /^sign up$/i })
      .getAttribute("href");

    const signup = new URL(href ?? "", SITE);
    expect(signup.pathname).toBe("/signup");
    expect(signup.searchParams.get("next")).toBe(APPROVAL);
  });
});
