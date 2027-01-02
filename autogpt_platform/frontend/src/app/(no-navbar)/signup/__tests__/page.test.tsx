import type { ReactNode } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import userEvent from "@testing-library/user-event";
import {
  act,
  render,
  screen,
  fireEvent,
  waitFor,
} from "@/tests/integrations/test-utils";
import SignupPage from "../page";
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import { IMPERSONATION_COOKIE_NAME } from "@/lib/constants";
import { ImpersonationState } from "@/lib/impersonation";

const mockUseAuth = vi.hoisted(() => vi.fn());
const mockSignupAction = vi.hoisted(() => vi.fn());
const capture = vi.hoisted(() => vi.fn());
const setMarketingOptOutFlag = vi.hoisted(() => vi.fn());
const mockToast = vi.hoisted(() => vi.fn());
const navigation = vi.hoisted(() => ({
  searchParams: new URLSearchParams(),
}));

vi.mock("next/navigation", () => ({
  useRouter: () => ({ replace: vi.fn(), push: vi.fn(), refresh: vi.fn() }),
  useSearchParams: () => navigation.searchParams,
  usePathname: () => "/signup",
}));

vi.mock("@/providers/onboarding/onboarding-provider", () => ({
  default: ({ children }: { children: ReactNode }) => <>{children}</>,
}));

vi.mock("@/lib/auth/hooks/useAuth", () => ({
  useAuth: mockUseAuth,
}));

vi.mock("../actions", () => ({
  signup: mockSignupAction,
}));

vi.mock("posthog-js", () => ({
  default: { __loaded: true, is_capturing: () => true, capture },
}));

vi.mock("@/services/analytics/marketing-opt-out-cookie", () => ({
  setMarketingOptOutFlag,
}));

vi.mock("@/components/molecules/Toast/use-toast", async (importOriginal) => ({
  ...(await importOriginal<object>()),
  useToast: () => ({ toasts: [], toast: mockToast, dismiss: vi.fn() }),
}));

const PROVIDER_LOGIN_URL = "/api/auth/login/with-provider";

function fillValidForm() {
  fireEvent.change(screen.getByLabelText("Email"), {
    target: { value: "new@example.com" },
  });
  fireEvent.change(screen.getByLabelText("Password", { selector: "input" }), {
    target: { value: "validpassword123" },
  });
}

function getLegalLine() {
  return screen.getByText(/By continuing you agree to our/);
}

function stubProviderFetch() {
  return vi
    .spyOn(globalThis, "fetch")
    .mockImplementation(async () => new Response(JSON.stringify({})));
}

function providerFetchCallOrder(
  fetchSpy: ReturnType<typeof stubProviderFetch>,
) {
  const index = fetchSpy.mock.calls.findIndex(
    ([input]) => input === PROVIDER_LOGIN_URL,
  );
  return fetchSpy.mock.invocationCallOrder[index];
}

describe("SignupPage", () => {
  beforeEach(() => {
    mockUseAuth.mockReturnValue({
      user: null,
      isUserLoading: false,
      isLoggedIn: false,
    });
    mockSignupAction.mockReset();
    mockSignupAction.mockResolvedValue({
      success: false,
      error: "user_already_exists",
    });
    capture.mockReset();
    setMarketingOptOutFlag.mockReset();
    mockToast.mockReset();
    navigation.searchParams = new URLSearchParams();
  });

  afterEach(() => {
    ImpersonationState.clear();
    vi.unstubAllEnvs();
    vi.restoreAllMocks();
    vi.useRealTimers();
  });

  test("shows existing user feedback from signup action", async () => {
    render(<SignupPage />);

    fireEvent.change(screen.getByLabelText("Email"), {
      target: { value: "existing@example.com" },
    });
    fireEvent.change(screen.getByLabelText("Password", { selector: "input" }), {
      target: { value: "validpassword123" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Sign up" }));

    await waitFor(() => {
      expect(mockSignupAction).toHaveBeenCalledWith(
        "existing@example.com",
        "validpassword123",
        false,
        null,
      );
    });

    expect(
      await screen.findByText("User with this email already exists"),
    ).toBeDefined();
  });

  test("hosted sign-up help offers support, not a waitlist", async () => {
    vi.stubEnv("NEXT_PUBLIC_BEHAVE_AS", "CLOUD");
    render(<SignupPage />);

    fillValidForm();
    fireEvent.click(screen.getByRole("button", { name: "Sign up" }));

    await screen.findByText("User with this email already exists");
    expect(
      screen
        .getByRole("link", { name: "contact@agpt.co" })
        .getAttribute("href"),
    ).toBe("mailto:contact@agpt.co");
    expect(screen.queryAllByText(/closed beta|waitlist/i)).toHaveLength(0);
    expect(screen.queryByText(/may not be allowed to sign up/i)).toBeNull();
  });

  test("self-hosted sign-up help points to agpt.co for the hosted version", async () => {
    vi.stubEnv("NEXT_PUBLIC_BEHAVE_AS", "LOCAL");
    render(<SignupPage />);

    fillValidForm();
    fireEvent.click(screen.getByRole("button", { name: "Sign up" }));

    await screen.findByText("User with this email already exists");
    expect(
      screen.getByRole("link", { name: "agpt.co" }).getAttribute("href"),
    ).toBe("https://agpt.co");
    expect(screen.queryAllByText(/waitlist/i)).toHaveLength(0);
  });

  test.each([
    ["new@agpt.com", true],
    ["new@agpt.co.uk", true],
    ["NEW@AGPT.CO", false],
  ])(
    "only the exact @agpt.co domain is sent to Google SSO (%s)",
    async (email, reachesSignupAction) => {
      render(<SignupPage />);
      fillValidForm();
      fireEvent.change(screen.getByLabelText("Email"), {
        target: { value: email },
      });
      fireEvent.click(screen.getByRole("button", { name: "Sign up" }));

      if (reachesSignupAction) {
        await waitFor(() => expect(mockSignupAction).toHaveBeenCalledTimes(1));
      } else {
        await waitFor(() =>
          expect(mockToast).toHaveBeenCalledWith(
            expect.objectContaining({
              title:
                "Please use Google SSO to create an account using an AutoGPT email.",
            }),
          ),
        );
        expect(mockSignupAction).not.toHaveBeenCalled();
      }
    },
  );

  test("drops leftover admin impersonation before a password sign-up", async () => {
    ImpersonationState.set("someone-elses-user-id", "admin-1");
    expect(document.cookie).toContain(`${IMPERSONATION_COOKIE_NAME}=`);
    let impersonationAtSignup: string | null = "unset";
    mockSignupAction.mockImplementation(async () => {
      impersonationAtSignup = ImpersonationState.get();
      return { success: false, error: "user_already_exists" };
    });
    render(<SignupPage />);

    fillValidForm();
    fireEvent.click(screen.getByRole("button", { name: "Sign up" }));

    await waitFor(() => expect(mockSignupAction).toHaveBeenCalledTimes(1));
    expect(impersonationAtSignup).toBeNull();
    expect(document.cookie).not.toContain(`${IMPERSONATION_COOKIE_NAME}=`);
  });

  test("drops leftover admin impersonation before a Google sign-up", async () => {
    ImpersonationState.set("someone-elses-user-id", "admin-1");
    expect(document.cookie).toContain(`${IMPERSONATION_COOKIE_NAME}=`);
    vi.stubEnv("NEXT_PUBLIC_BEHAVE_AS", "CLOUD");
    let stateAtProviderRequest: { session: string | null; cookie: string } = {
      session: "unset",
      cookie: "unset",
    };
    const fetchSpy = vi
      .spyOn(globalThis, "fetch")
      .mockImplementation(async () => {
        stateAtProviderRequest = {
          session: ImpersonationState.get(),
          cookie: document.cookie,
        };
        return new Response(JSON.stringify({}));
      });
    render(<SignupPage />);

    fireEvent.click(
      screen.getByRole("button", { name: /continue with google/i }),
    );

    await waitFor(() => expect(providerFetchCallOrder(fetchSpy)).toBeDefined());
    expect(stateAtProviderRequest.session).toBeNull();
    expect(stateAtProviderRequest.cookie).not.toContain(
      `${IMPERSONATION_COOKIE_NAME}=`,
    );
  });

  test("signs up without a terms checkbox", async () => {
    render(<SignupPage />);

    expect(screen.queryByRole("checkbox")).toBeNull();
    expect(screen.queryByText(/I agree to the/)).toBeNull();

    fillValidForm();
    fireEvent.click(screen.getByRole("button", { name: "Sign up" }));

    await waitFor(() => expect(mockSignupAction).toHaveBeenCalledTimes(1));
  });

  test("asks for the password once, with the Show toggle and new-password autofill", () => {
    render(<SignupPage />);

    const passwordFields = screen.getAllByLabelText(/password/i, {
      selector: "input",
    });
    expect(passwordFields).toHaveLength(1);
    const [password] = passwordFields;
    expect(password.getAttribute("autocomplete")).toBe("new-password");
    expect(password.getAttribute("type")).toBe("password");

    fireEvent.click(screen.getByRole("button", { name: "Show password" }));

    expect(password.getAttribute("type")).toBe("text");
    expect(screen.getByRole("button", { name: "Hide password" })).toBeDefined();
  });

  test("puts the Log in link under the title, keeping ?next=", () => {
    navigation.searchParams = new URLSearchParams({
      next: "/library?tab=runs",
    });

    render(<SignupPage />);

    const logInLinks = screen.getAllByRole("link", { name: "Log in" });
    expect(logInLinks).toHaveLength(1);
    const [logIn] = logInLinks;
    expect(logIn.getAttribute("href")).toBe(
      "/login?next=%2Flibrary%3Ftab%3Druns",
    );
    expect(logIn.parentElement?.textContent).toBe("Already a member? Log in");

    const header = screen.getByRole("heading", {
      name: "Create your account",
    }).parentElement;
    expect(header?.textContent).toBe(
      "Create your accountAlready a member? Log in",
    );
    expect(header?.nextElementSibling?.tagName).toBe("FORM");
  });

  test("shows the legal line with the terms and privacy links", () => {
    render(<SignupPage />);

    expect(getLegalLine().textContent).toBe(
      "By continuing you agree to our Terms of Use and Privacy Policy. We may email you product updates and offers; opt out.",
    );

    const terms = screen.getByRole("link", { name: "Terms of Use" });
    expect(terms.getAttribute("href")).toBe(
      "https://agpt.co/legal/platform-terms-of-use",
    );
    expect(terms.getAttribute("target")).toBe("_blank");
    expect(terms.getAttribute("rel")).toBe("noopener noreferrer");

    const privacy = screen.getByRole("link", { name: "Privacy Policy" });
    expect(privacy.getAttribute("href")).toBe(
      "https://agpt.co/legal/platform-privacy-policy",
    );
    expect(privacy.getAttribute("target")).toBe("_blank");
    expect(privacy.getAttribute("rel")).toBe("noopener noreferrer");
  });

  test("renders the legal line right after the form when there is no Google button", () => {
    render(<SignupPage />);

    expect(
      screen.queryByRole("button", { name: /continue with google/i }),
    ).toBeNull();
    const previous = getLegalLine().previousElementSibling;
    expect(previous?.tagName).toBe("FORM");
    expect(previous?.lastElementChild?.textContent).toBe("Sign up");
  });

  test("renders the legal line right after the social sign-in buttons in cloud", () => {
    vi.stubEnv("NEXT_PUBLIC_BEHAVE_AS", "CLOUD");
    vi.stubEnv("NEXT_PUBLIC_AUTH_MICROSOFT_ENABLED", "true");

    render(<SignupPage />);

    const buttons = getLegalLine().previousElementSibling;
    expect(
      buttons?.contains(
        screen.getByRole("button", { name: /continue with google/i }),
      ),
    ).toBe(true);
    expect(
      buttons?.contains(
        screen.getByRole("button", { name: /continue with microsoft/i }),
      ),
    ).toBe(true);
  });

  test("opting out swaps the sentence, keeps focus on the toggle and submits the opt-out", async () => {
    const user = userEvent.setup();
    render(<SignupPage />);

    const toggle = screen.getByRole("button", { name: "opt out" });
    await user.click(toggle);

    expect(getLegalLine().textContent).toBe(
      "By continuing you agree to our Terms of Use and Privacy Policy. You won't get marketing emails. Undo.",
    );
    expect(screen.getByRole("button", { name: "Undo" })).toBe(toggle);
    expect(document.activeElement).toBe(toggle);
    expect(
      screen
        .getByText("You won't get marketing emails.")
        .closest("[aria-live]")
        ?.getAttribute("aria-live"),
    ).toBe("polite");
    expect(screen.queryByText(/We may email you/)).toBeNull();

    fillValidForm();
    fireEvent.click(screen.getByRole("button", { name: "Sign up" }));

    await waitFor(() => {
      expect(mockSignupAction).toHaveBeenCalledWith(
        "new@example.com",
        "validpassword123",
        true,
        null,
      );
    });
  });

  test("Undo restores the copy and submits without an opt-out", async () => {
    const user = userEvent.setup();
    render(<SignupPage />);

    const toggle = screen.getByRole("button", { name: "opt out" });
    await user.click(toggle);
    await user.click(screen.getByRole("button", { name: "Undo" }));

    expect(getLegalLine().textContent).toBe(
      "By continuing you agree to our Terms of Use and Privacy Policy. We may email you product updates and offers; opt out.",
    );
    expect(screen.getByRole("button", { name: "opt out" })).toBe(toggle);
    expect(document.activeElement).toBe(toggle);

    fillValidForm();
    fireEvent.click(screen.getByRole("button", { name: "Sign up" }));

    await waitFor(() => {
      expect(mockSignupAction).toHaveBeenCalledWith(
        "new@example.com",
        "validpassword123",
        false,
        null,
      );
    });
  });

  test("captures the opt-out once with only its surface and never on Undo", async () => {
    const user = userEvent.setup();
    render(<SignupPage />);

    expect(capture).not.toHaveBeenCalled();

    await user.click(screen.getByRole("button", { name: "opt out" }));
    expect(capture.mock.calls).toEqual([
      ["marketing_opted_out", { surface: "signup" }],
    ]);

    await user.click(screen.getByRole("button", { name: "Undo" }));
    expect(capture).toHaveBeenCalledTimes(1);
  });

  test("Google signup carries an opt-out across the redirect, set before leaving", async () => {
    vi.stubEnv("NEXT_PUBLIC_BEHAVE_AS", "CLOUD");
    const fetchSpy = stubProviderFetch();
    const user = userEvent.setup();
    render(<SignupPage />);

    await user.click(screen.getByRole("button", { name: "opt out" }));
    await user.click(
      screen.getByRole("button", { name: /continue with google/i }),
    );

    await waitFor(() => {
      expect(fetchSpy).toHaveBeenCalledWith(
        PROVIDER_LOGIN_URL,
        expect.objectContaining({ method: "POST" }),
      );
    });
    expect(setMarketingOptOutFlag.mock.calls).toEqual([[true]]);
    expect(setMarketingOptOutFlag.mock.invocationCallOrder[0]).toBeLessThan(
      providerFetchCallOrder(fetchSpy),
    );
  });

  test("Google signup clears any stale opt-out when the user did not opt out", async () => {
    vi.stubEnv("NEXT_PUBLIC_BEHAVE_AS", "CLOUD");
    const fetchSpy = stubProviderFetch();
    const user = userEvent.setup();
    render(<SignupPage />);

    await user.click(
      screen.getByRole("button", { name: /continue with google/i }),
    );

    await waitFor(() => {
      expect(fetchSpy).toHaveBeenCalledWith(
        PROVIDER_LOGIN_URL,
        expect.objectContaining({ method: "POST" }),
      );
    });
    expect(setMarketingOptOutFlag.mock.calls).toEqual([[false]]);
    expect(setMarketingOptOutFlag.mock.invocationCallOrder[0]).toBeLessThan(
      providerFetchCallOrder(fetchSpy),
    );
    expect(capture).not.toHaveBeenCalled();
  });

  test.each([
    { optOut: true, label: "with an opt-out" },
    { optOut: false, label: "without an opt-out" },
  ])(
    "email signup $label clears the Google opt-out cookie before creating the account",
    async ({ optOut }) => {
      const user = userEvent.setup();
      render(<SignupPage />);

      if (optOut)
        await user.click(screen.getByRole("button", { name: "opt out" }));
      fillValidForm();
      fireEvent.click(screen.getByRole("button", { name: "Sign up" }));

      await waitFor(() => expect(mockSignupAction).toHaveBeenCalled());
      // The server action records the refusal itself; a cookie left set would
      // be applied to whichever Google sign-in comes next in this browser.
      expect(setMarketingOptOutFlag.mock.calls).toEqual([[false]]);
      expect(setMarketingOptOutFlag.mock.invocationCallOrder[0]).toBeLessThan(
        mockSignupAction.mock.invocationCallOrder[0],
      );
    },
  );

  test.each([true, false])(
    "an email signup that must verify its address leaves no opt-out cookie (opted out: %s)",
    async (optOut) => {
      // No session yet, so the action records nothing: the emailed link
      // itself carries the refusal to /auth/callback (see actions.ts).
      mockSignupAction.mockResolvedValue({
        success: true,
        verificationRequired: true,
        email: "new@example.com",
      });
      const user = userEvent.setup();
      render(<SignupPage />);

      if (optOut)
        await user.click(screen.getByRole("button", { name: "opt out" }));
      fillValidForm();
      fireEvent.click(screen.getByRole("button", { name: "Sign up" }));

      expect(await screen.findByText("new@example.com")).toBeDefined();
      expect(setMarketingOptOutFlag.mock.calls).toEqual([[false]]);
      expect(mockSignupAction.mock.calls[0][2]).toBe(optOut);
    },
  );

  test("locks the opt-out toggle while an email signup is pending and frees it on failure", async () => {
    let finishSignup: (result: unknown) => void = () => undefined;
    mockSignupAction.mockReturnValue(
      new Promise((resolve) => {
        finishSignup = resolve;
      }),
    );
    const user = userEvent.setup();
    render(<SignupPage />);

    fillValidForm();
    fireEvent.click(screen.getByRole("button", { name: "Sign up" }));

    await waitFor(() => {
      expect(mockSignupAction).toHaveBeenCalledWith(
        "new@example.com",
        "validpassword123",
        false,
        null,
      );
    });
    const toggle = screen.getByRole<HTMLButtonElement>("button", {
      name: "opt out",
    });
    await waitFor(() => expect(toggle.disabled).toBe(true));

    await user.click(toggle);

    expect(getLegalLine().textContent).toBe(
      "By continuing you agree to our Terms of Use and Privacy Policy. We may email you product updates and offers; opt out.",
    );
    expect(capture).not.toHaveBeenCalled();

    finishSignup({ success: false, error: "Signup failed" });
    await waitFor(() => expect(toggle.disabled).toBe(false));

    await user.click(toggle);

    expect(getLegalLine().textContent).toBe(
      "By continuing you agree to our Terms of Use and Privacy Policy. You won't get marketing emails. Undo.",
    );
    expect(capture.mock.calls).toEqual([
      ["marketing_opted_out", { surface: "signup" }],
    ]);
  });

  test("locks the opt-out toggle while a Google signup is starting and frees it on failure", async () => {
    vi.stubEnv("NEXT_PUBLIC_BEHAVE_AS", "CLOUD");
    let finishProviderStart: (response: Response) => void = () => undefined;
    vi.spyOn(globalThis, "fetch").mockImplementation((input) =>
      input === PROVIDER_LOGIN_URL
        ? new Promise<Response>((resolve) => {
            finishProviderStart = resolve;
          })
        : Promise.resolve(new Response(JSON.stringify({}))),
    );
    const user = userEvent.setup();
    render(<SignupPage />);

    await user.click(
      screen.getByRole("button", { name: /continue with google/i }),
    );

    expect(setMarketingOptOutFlag.mock.calls).toEqual([[false]]);
    const toggle = screen.getByRole<HTMLButtonElement>("button", {
      name: "opt out",
    });
    await waitFor(() => expect(toggle.disabled).toBe(true));

    await user.click(toggle);

    expect(getLegalLine().textContent).toBe(
      "By continuing you agree to our Terms of Use and Privacy Policy. We may email you product updates and offers; opt out.",
    );
    expect(capture).not.toHaveBeenCalled();

    finishProviderStart(
      new Response(JSON.stringify({ error: "Provider unavailable" }), {
        status: 500,
      }),
    );
    await waitFor(() => expect(toggle.disabled).toBe(false));

    await user.click(toggle);

    expect(getLegalLine().textContent).toBe(
      "By continuing you agree to our Terms of Use and Privacy Policy. You won't get marketing emails. Undo.",
    );
    expect(capture.mock.calls).toEqual([
      ["marketing_opted_out", { surface: "signup" }],
    ]);
  });

  test("stays busy during a second attempt, whatever is left of the first", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    render(<SignupPage />);
    fillValidForm();
    fireEvent.click(screen.getByRole("button", { name: "Sign up" }));
    await screen.findByText("User with this email already exists");

    mockSignupAction.mockReturnValue(new Promise(() => {}));
    fireEvent.click(screen.getByRole("button", { name: "Sign up" }));
    await waitFor(() => expect(mockSignupAction).toHaveBeenCalledTimes(2));
    await act(() => vi.advanceTimersByTimeAsync(5_000));

    expect(screen.queryByRole("button", { name: "Sign up" })).toBeNull();
    expect(
      screen
        .getByRole("button", { name: /signing up/i })
        .hasAttribute("disabled"),
    ).toBe(true);
  });

  test("leaves no timer pending once it unmounts after a signup attempt", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    const { unmount } = render(<SignupPage />);

    fillValidForm();
    fireEvent.click(screen.getByRole("button", { name: "Sign up" }));
    await screen.findByText("User with this email already exists");
    unmount();

    expect(vi.getTimerCount()).toBe(0);
  });

  test("leaves no timer pending when it unmounts before a signup attempt settles", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    let settle: (result: unknown) => void = () => {};
    mockSignupAction.mockReturnValue(
      new Promise((resolve) => {
        settle = resolve;
      }),
    );
    const { unmount } = render(<SignupPage />);

    fillValidForm();
    fireEvent.click(screen.getByRole("button", { name: "Sign up" }));
    await waitFor(() => expect(mockSignupAction).toHaveBeenCalledTimes(1));
    unmount();
    settle({ success: false, error: "user_already_exists" });
    await new Promise((resolve) => setTimeout(resolve, 0));

    expect(vi.getTimerCount()).toBe(0);
  });

  test("keeps Google unavailable while a Microsoft sign-up is starting", async () => {
    vi.stubEnv("NEXT_PUBLIC_BEHAVE_AS", "CLOUD");
    vi.stubEnv("NEXT_PUBLIC_AUTH_MICROSOFT_ENABLED", "true");
    let finish = () => {};
    const settled = new Promise<Response>((resolve) => {
      finish = () => resolve(new Response(JSON.stringify({})));
    });
    const passThrough = globalThis.fetch;
    vi.spyOn(globalThis, "fetch").mockImplementation((input, init) =>
      input === PROVIDER_LOGIN_URL ? settled : passThrough(input, init),
    );

    try {
      render(<SignupPage />);
      fireEvent.click(
        screen.getByRole("button", { name: /continue with microsoft/i }),
      );

      // Two sign-ups at once would race their redirects.
      await waitFor(() =>
        expect(
          screen
            .getByRole("button", { name: /continue with google/i })
            .hasAttribute("disabled"),
        ).toBe(true),
      );
    } finally {
      finish();
      await settled;
    }
  });

  test("does not link to the demo tour", () => {
    render(<SignupPage />);

    expect(screen.getByRole("button", { name: "Sign up" })).toBeDefined();
    expect(screen.queryByText(/watch the demo/i)).toBeNull();
    expect(
      screen
        .queryAllByRole("link")
        .some((link) => link.getAttribute("href")?.startsWith("/tour")),
    ).toBe(false);
  });

  test("does not server-render an interactive form before auth initializes", () => {
    const markup = renderToStaticMarkup(<SignupPage />);

    expect(markup).not.toContain('id="password"');
    expect(markup).not.toContain('type="submit"');
  });

  test("preserves form input during a background auth refresh", () => {
    const { rerender } = render(<SignupPage />);

    fireEvent.change(screen.getByLabelText("Email"), {
      target: { value: "draft@example.com" },
    });

    mockUseAuth.mockReturnValue({
      user: null,
      isUserLoading: true,
      isLoggedIn: false,
    });
    rerender(<SignupPage />);

    expect((screen.getByLabelText("Email") as HTMLInputElement).value).toBe(
      "draft@example.com",
    );
  });
});
