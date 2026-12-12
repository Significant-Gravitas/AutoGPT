import type { ReactNode } from "react";
import { http, HttpResponse } from "msw";
import { server } from "@/mocks/mock-server";
import {
  act,
  fireEvent,
  render,
  screen,
  waitFor,
} from "@/tests/integrations/test-utils";
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import SignupPage from "../page";

// SECRT-3983: a person with no account follows "Sign up" from the login page
// an app's approval page sent them to. The new account has to come back to
// that address with its whole query: the app checks `state` and
// `code_challenge` when the answer reaches it.

const routerReplace = vi.hoisted(() => vi.fn());
const mockSignupAction = vi.hoisted(() => vi.fn());
const navigation = vi.hoisted(() => ({
  searchParams: new URLSearchParams(),
}));

vi.mock("next/navigation", () => ({
  useRouter: () => ({
    replace: routerReplace,
    push: vi.fn(),
    refresh: vi.fn(),
  }),
  useSearchParams: () => navigation.searchParams,
  usePathname: () => "/signup",
}));

vi.mock("@/providers/onboarding/onboarding-provider", () => ({
  default: ({ children }: { children: ReactNode }) => <>{children}</>,
}));

vi.mock("@/lib/auth/hooks/useAuth", () => ({
  useAuth: () => ({ user: null, isUserLoading: false, isLoggedIn: false }),
}));

vi.mock("../actions", () => ({
  signup: mockSignupAction,
}));

vi.mock("@/components/molecules/Toast/use-toast", async (importOriginal) => ({
  ...(await importOriginal<object>()),
  useToast: () => ({ toasts: [], toast: vi.fn(), dismiss: vi.fn() }),
}));

// What a program setting up a computer opens.
const APPROVAL =
  "/auth/authorize?response_type=code&client_id=autogpt-local-executor&redirect_uri=http%3A%2F%2Flocalhost%3A41899%2Fcallback&scope=CONNECT_LOCAL_EXECUTOR&code_challenge=E9Melhoa2OwvFrEMTJguCHaoeK1t8URWbuGJSstw-cM&code_challenge_method=S256&state=af0ifjsldkj";
const EMAIL = "new@example.com";
const PASSWORD = "validpassword123";

// As the login page's "Sign up" link writes it.
function openSignupFromApproval() {
  navigation.searchParams = new URLSearchParams(
    `next=${encodeURIComponent(APPROVAL)}`,
  );
  render(<SignupPage />);
}

function submitSignupForm() {
  fireEvent.change(screen.getByLabelText("Email"), {
    target: { value: EMAIL },
  });
  fireEvent.change(screen.getByLabelText("Password", { selector: "input" }), {
    target: { value: PASSWORD },
  });
  fireEvent.click(screen.getByRole("button", { name: "Sign up" }));
}

async function waitOutCooldown() {
  // Each second re-arms its timer after a render, and shouldAdvanceTime moves
  // the fake clock in 20ms steps meanwhile, so the countdown can trail exactly
  // 60s by a step: tick until the button frees up instead.
  for (let second = 0; second < 65; second++) {
    if (screen.queryByRole("button", { name: "Resend email" })) return;
    await act(async () => {
      vi.advanceTimersByTime(1000);
    });
  }
}

describe("Signing up from an app's approval page", () => {
  beforeEach(() => {
    routerReplace.mockReset();
    mockSignupAction.mockReset();
    vi.stubEnv("NEXT_PUBLIC_BEHAVE_AS", "CLOUD");
    vi.stubEnv("NEXT_PUBLIC_AUTH_MICROSOFT_ENABLED", "true");
  });

  afterEach(() => {
    vi.useRealTimers();
    vi.unstubAllEnvs();
    vi.restoreAllMocks();
  });

  test("a new email account is sent back to it, ahead of onboarding", async () => {
    mockSignupAction.mockResolvedValue({ success: true, next: "/onboarding" });
    openSignupFromApproval();

    submitSignupForm();

    await waitFor(() => expect(routerReplace).toHaveBeenCalledWith(APPROVAL));
    expect(routerReplace).toHaveBeenCalledTimes(1);
  });

  test("where email has to be verified first, the emailed link carries it", async () => {
    mockSignupAction.mockResolvedValue({
      success: true,
      verificationRequired: true,
      email: EMAIL,
    });
    openSignupFromApproval();

    submitSignupForm();

    expect(
      await screen.findByRole("heading", { name: "Check your inbox" }),
    ).toBeDefined();
    // The action builds the link from its `next` argument.
    expect(mockSignupAction).toHaveBeenCalledWith(
      EMAIL,
      PASSWORD,
      false,
      APPROVAL,
      "",
    );
    expect(routerReplace).not.toHaveBeenCalled();
  });

  test("a link sent again carries it too", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    const resent: Array<{ callbackURL: string }> = [];
    server.use(
      http.post("*/api/auth/send-verification-email", async ({ request }) => {
        resent.push((await request.json()) as { callbackURL: string });
        return HttpResponse.json({ status: true });
      }),
    );
    mockSignupAction.mockResolvedValue({
      success: true,
      verificationRequired: true,
      email: EMAIL,
    });
    openSignupFromApproval();

    submitSignupForm();
    await screen.findByRole("heading", { name: "Check your inbox" });
    await waitOutCooldown();
    fireEvent.click(screen.getByRole("button", { name: "Resend email" }));

    await waitFor(() => expect(resent).toHaveLength(1));
    const link = new URL(resent[0].callbackURL, "http://localhost:3000");
    expect(resent[0].callbackURL.startsWith("/auth/callback?")).toBe(true);
    expect(link.searchParams.get("method")).toBe("email");
    expect(link.searchParams.get("next")).toBe(APPROVAL);
    // The countdown starts again; nothing is left waiting on it.
    await screen.findByRole("button", { name: "Resend email in 60s" });
  });

  test.each([
    ["Continue with Google", "google", ["next"]],
    ["Continue with Microsoft", "microsoft", ["provider", "next"]],
  ])("%s asks to come back by way of it", async (button, provider, keys) => {
    const fetchSpy = vi
      .spyOn(globalThis, "fetch")
      .mockImplementation(async () => new Response(JSON.stringify({})));
    openSignupFromApproval();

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
    const sent = JSON.parse(String(init?.body));
    expect(sent.provider).toBe(provider);
    const callback = new URL(sent.redirectTo);
    expect(callback.origin).toBe(window.location.origin);
    expect(callback.pathname).toBe("/auth/callback");
    expect([...callback.searchParams.keys()]).toEqual(keys);
    expect(callback.searchParams.get("next")).toBe(APPROVAL);
  });

  test("the Log in link carries it back to the login page", () => {
    openSignupFromApproval();

    const href = screen
      .getByRole("link", { name: /^log in$/i })
      .getAttribute("href");

    const login = new URL(href ?? "", "http://localhost:3000");
    expect(login.pathname).toBe("/login");
    expect(login.searchParams.get("next")).toBe(APPROVAL);
  });
});
