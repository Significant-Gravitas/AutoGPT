import { http, HttpResponse } from "msw";
import userEvent from "@testing-library/user-event";
import { NuqsTestingAdapter } from "nuqs/adapters/testing";
import {
  afterEach,
  beforeEach,
  describe,
  expect,
  it,
  onTestFinished,
  vi,
} from "vitest";

import { getGetV2ListPendingInvitationsForCurrentUserMockHandler } from "@/app/api/__generated__/endpoints/invitations/invitations.msw";
import { getGetV1CheckIfOnboardingIsCompletedMockHandler } from "@/app/api/__generated__/endpoints/onboarding/onboarding.msw";
import {
  getGetV2ListOrganizationMembersMockHandler,
  getGetV2ListWorkspacesMockHandler,
} from "@/app/api/__generated__/endpoints/orgs/orgs.msw";
import type { InvitationRefusalCode } from "@/app/api/__generated__/models/invitationRefusalCode";
import type { InvitationDetailsResponse } from "@/app/api/__generated__/models/invitationDetailsResponse";
import type { OrgMemberResponse } from "@/app/api/__generated__/models/orgMemberResponse";
import type { OrgResponse } from "@/app/api/__generated__/models/orgResponse";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import type { UserInvitationResponse } from "@/app/api/__generated__/models/userInvitationResponse";
import { server } from "@/mocks/mock-server";
import { useOrgTeamStore } from "@/services/org-team/store";
import {
  act,
  fireEvent,
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";

import OrgInvitePage from "../page";

const TOKEN = "3b2f8f0e-6a1d-4b7e-9c61-2f0e8a7d5c11";
const DETAILS_PATH = "/api/proxy/api/invitations/:token/details";
const ACCEPT_PATH = "/api/proxy/api/invitations/:token/accept";
const DECLINE_PATH = "/api/proxy/api/invitations/:token/decline";
const ORGS_PATH = "/api/proxy/api/orgs";

const DETAILS: InvitationDetailsResponse = {
  org_id: "org-acme",
  org_name: "Acme Inc",
  invited_by: "Jane Doe",
  email: "sam@example.com",
  email_matches: true,
  status: "pending",
  is_member: false,
  is_admin: false,
  is_billing_manager: false,
  expires_at: new Date("2026-12-29T17:00:00Z"),
};

const ANOTHER_ACCOUNTS_VIEW: InvitationDetailsResponse = {
  org_id: null,
  org_name: "Acme Inc",
  invited_by: null,
  email: "s•••@example.com",
  email_matches: false,
  status: null,
  is_member: false,
  is_admin: null,
  is_billing_manager: null,
  expires_at: null,
};

const WAITING: UserInvitationResponse = {
  id: "inv-acme",
  org_id: "org-acme",
  org_name: "Acme Inc",
  org_slug: "acme",
  is_admin: false,
  is_billing_manager: false,
  expires_at: new Date("2026-12-29T17:00:00Z"),
  created_at: new Date("2026-12-21T12:00:00Z"),
};

const GENERAL: TeamResponse = {
  id: "team-general",
  name: "General",
  slug: "general",
  description: null,
  is_default: true,
  join_policy: "OPEN",
  org_id: "org-acme",
  member_count: 3,
  is_member: true,
  created_at: new Date("2026-01-01T00:00:00Z"),
};
const DESIGN = {
  ...GENERAL,
  id: "team-design",
  name: "Design",
  is_default: false,
};

const OWNER: OrgMemberResponse = {
  id: "m-owner",
  user_id: "user-owner",
  email: "olga@acme.test",
  name: "Olga Owner",
  is_owner: true,
  is_admin: true,
  is_billing_manager: false,
  is_you: false,
  joined_at: new Date("2026-01-01T00:00:00Z"),
};
const JANE = {
  ...OWNER,
  id: "m-jane",
  user_id: "user-jane",
  name: "Jane Doe",
  is_owner: false,
};
const SAM = { ...JANE, id: "m-sam", user_id: "user-sam", name: "Sam" };

const ACME: OrgResponse = {
  id: "org-acme",
  name: "Acme Inc",
  slug: "acme",
  avatar_url: null,
  description: null,
  is_personal: false,
  member_count: 2,
  created_at: new Date("2026-01-01T00:00:00Z"),
};

const mockUseParams = vi.hoisted(() => vi.fn());
const mockUseAuth = vi.hoisted(() => vi.fn());
const mockLogOut = vi.hoisted(() => vi.fn());
const mockReplace = vi.hoisted(() => vi.fn());
const mockPush = vi.hoisted(() => vi.fn());
const mockRefreshSession = vi.hoisted(() => vi.fn());
const mockSignup = vi.hoisted(() => vi.fn());
const mockToast = vi.hoisted(() => vi.fn());

vi.mock("@/components/molecules/Toast/use-toast", async (importOriginal) => ({
  ...(await importOriginal<
    typeof import("@/components/molecules/Toast/use-toast")
  >()),
  useToast: () => ({ toast: mockToast, dismiss: vi.fn() }),
}));

vi.mock("next/navigation", () => ({
  useParams: mockUseParams,
  usePathname: () => `/org/invite/${TOKEN}`,
  useRouter: () => ({
    back: vi.fn(),
    forward: vi.fn(),
    prefetch: vi.fn(),
    push: mockPush,
    refresh: vi.fn(),
    replace: mockReplace,
  }),
  useSearchParams: () => new URLSearchParams(),
}));

vi.mock("@/lib/auth/hooks/useAuth", () => ({ useAuth: mockUseAuth }));
vi.mock("@/app/(no-navbar)/signup/actions", () => ({ signup: mockSignup }));

function signIn(email = "sam@example.com", isVerified = true) {
  mockUseAuth.mockReturnValue({
    user: { id: "user-sam", email, email_verified: isVerified },
    isLoggedIn: true,
    isUserLoading: false,
    logOut: mockLogOut,
    refreshSession: mockRefreshSession,
  });
}

function signOut() {
  mockUseAuth.mockReturnValue({
    user: null,
    isLoggedIn: false,
    isUserLoading: false,
    logOut: mockLogOut,
    refreshSession: mockRefreshSession,
  });
}

function answerDetails(
  respond: () => Response | Promise<Response>,
  seen = vi.fn(),
) {
  server.use(
    http.get(DETAILS_PATH, ({ params }) => {
      seen(params.token);
      return respond();
    }),
  );
  return seen;
}

function detailsWith(changes: Partial<InvitationDetailsResponse>) {
  return () => HttpResponse.json({ ...DETAILS, ...changes });
}

function mockWaiting(waiting: UserInvitationResponse[]) {
  server.use(
    getGetV2ListPendingInvitationsForCurrentUserMockHandler(() => waiting),
  );
}

function mockCompany({ isOnboarded = true } = {}) {
  const joined = vi.fn();
  server.use(
    http.post(ACCEPT_PATH, ({ params }) => {
      joined(params.token);
      return HttpResponse.json({
        orgId: "org-acme",
        message: "Invitation accepted",
      });
    }),
    http.get(ORGS_PATH, () => HttpResponse.json([ACME])),
    getGetV2ListWorkspacesMockHandler([GENERAL, DESIGN]),
    getGetV2ListOrganizationMembersMockHandler([OWNER, JANE, SAM]),
    getGetV1CheckIfOnboardingIsCompletedMockHandler({
      is_completed: isOnboarded,
    }),
  );
  return joined;
}

function refuseJoining(
  detail: string,
  status = 409,
  code: InvitationRefusalCode = "no_longer_available",
) {
  server.use(
    http.post(ACCEPT_PATH, () =>
      HttpResponse.json({ detail, code }, { status }),
    ),
  );
}

const addressChanged = vi.fn();

function inviteLinksPage() {
  return (
    <NuqsTestingAdapter
      hasMemory
      onUrlUpdate={({ queryString }) => addressChanged(queryString)}
    >
      <OrgInvitePage />
    </NuqsTestingAdapter>
  );
}

function openPage() {
  return render(inviteLinksPage());
}

/** Holds the date still; timers run on. */
function setToday(now: string) {
  vi.useFakeTimers({ toFake: ["Date"], now: new Date(now) });
}

function button(name: string) {
  return screen.getByRole("button", { name });
}

function heading(name: string) {
  // A date in a heading holds together with non-breaking spaces.
  return screen.findByRole("heading", {
    name: (shown) => shown.replace(/\s+/g, " ") === name,
  });
}

const originalLocation = Object.getOwnPropertyDescriptor(window, "location");

afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllEnvs();
  if (originalLocation) {
    Object.defineProperty(window, "location", originalLocation);
  } else {
    Reflect.deleteProperty(window, "location");
  }
});

beforeEach(() => {
  vi.clearAllMocks();
  setToday("2026-12-22T17:00:00Z");
  vi.stubEnv("NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS", "true");
  mockWaiting([]);
  mockUseParams.mockReturnValue({ token: TOKEN });
  signIn();
  useOrgTeamStore.setState({
    activeOrgID: "org-personal",
    orgs: [],
    isLoaded: true,
  });
  Object.defineProperty(window, "location", {
    configurable: true,
    value: {
      href: `http://localhost/org/invite/${TOKEN}`,
      reload: vi.fn(),
      origin: "http://localhost",
      pathname: `/org/invite/${TOKEN}`,
      search: "",
    },
  });
});

describe("the invitation's page, signed out", () => {
  beforeEach(signOut);

  async function fillAndSend() {
    await userEvent.type(screen.getByLabelText("Email"), "sam@example.com");
    await userEvent.type(
      screen.getByLabelText("Password", { selector: "input" }),
      "a-long-password",
    );
    await userEvent.click(button("Create account"));
  }

  it("makes the account on the page, then asks the question there", async () => {
    const seen = answerDetails(detailsWith({}));
    mockSignup.mockResolvedValue({ success: true, next: "/onboarding" });
    mockRefreshSession.mockImplementation(async () => {
      signIn();
      return { user: { id: "user-sam" } };
    });
    const { rerender } = openPage();

    expect(await heading("You have an invitation")).toBeDefined();
    expect(seen).not.toHaveBeenCalled();
    await fillAndSend();

    await waitFor(() => expect(mockRefreshSession).toHaveBeenCalled());
    expect(mockSignup).toHaveBeenCalledWith(
      "sam@example.com",
      "a-long-password",
      false,
      `/org/invite/${TOKEN}`,
    );
    // The auth store, a stand-in here, would render the page again.
    rerender(inviteLinksPage());
    expect(await heading("Join Acme Inc?")).toBeDefined();
    expect(mockReplace).not.toHaveBeenCalled();
  });

  it("loads the page again when the new session can't be read", async () => {
    mockSignup.mockResolvedValue({ success: true, next: "/onboarding" });
    mockRefreshSession.mockResolvedValue({ user: null });
    openPage();
    await fillAndSend();

    await waitFor(() => expect(window.location.reload).toHaveBeenCalledOnce());
  });

  it("sends someone with an account to sign in, and back here", async () => {
    openPage();

    const back = encodeURIComponent(`/org/invite/${TOKEN}`);
    expect(
      screen.getByRole("link", { name: "Sign in" }).getAttribute("href"),
    ).toBe(`/login?next=${back}`);
  });

  it("says an address is taken, and leads to signing in", async () => {
    mockSignup.mockResolvedValue({
      success: false,
      error: "user_already_exists",
    });
    openPage();
    await fillAndSend();

    const note = await screen.findByRole("alert");
    expect(note.textContent).toBe(
      "This address already has an account. Sign in to open your invitation.",
    );
    expect(within(note).getByRole("link", { name: "Sign in" })).toBeDefined();
  });

  it("asks to confirm the address first where the server wants that", async () => {
    mockSignup.mockResolvedValue({
      success: true,
      verificationRequired: true,
      email: "sam@example.com",
    });
    openPage();
    const lifetime =
      "Invitations stay open for 7 days. If your email is older than that, ask the person who invited you for a new one first.";
    expect(screen.getByText(lifetime)).toBeDefined();
    await fillAndSend();

    expect(await heading("Check your inbox")).toBeDefined();
    expect(screen.queryByText(lifetime)).toBeNull();
    expect(
      screen.getByText(
        /you'll come back here, signed in, to see your invitation/,
      ),
    ).toBeDefined();
    await userEvent.click(button("Start again"));
    expect(await heading("You have an invitation")).toBeDefined();
  });

  it("refuses a malformed link without asking the server", async () => {
    mockUseParams.mockReturnValue({ token: "../../api/orgs" });
    const seen = answerDetails(detailsWith({}));
    openPage();

    expect(await heading("This invitation link isn't complete")).toBeDefined();
    expect(
      screen.getByRole("link", { name: "Sign in to AutoGPT" }),
    ).toBeDefined();
    expect(seen).not.toHaveBeenCalled();
  });
});

describe("the question on the page", () => {
  it.each([
    [
      {},
      "invited you as a member",
      /Otto and the workflows Acme Inc has built/,
    ],
    [
      { is_admin: true },
      "invited you as an admin",
      /manage Acme Inc's people and teams/,
    ],
    [
      { is_billing_manager: true },
      "invited you as a billing manager",
      /see Acme Inc's plan and spend/,
    ],
    [
      { is_admin: true, is_billing_manager: true },
      "invited you as an admin and billing manager",
      /manage Acme Inc's people, teams, plan and spend/,
    ],
  ])("says who invites them, and to what: %o", async (role, line, meaning) => {
    answerDetails(detailsWith(role));
    openPage();

    expect(await heading("Join Acme Inc?")).toBeDefined();
    expect(screen.getByText("Jane Doe")).toBeDefined();
    expect(screen.getByText(line)).toBeDefined();
    expect(screen.getByText(meaning)).toBeDefined();
    expect(
      screen.getByText("Not now keeps it open until Mon, Dec 28."),
    ).toBeDefined();
    expect(screen.getByText("Signed in as sam@example.com")).toBeDefined();
  });

  it.each([
    ["UTC", "2026-12-22T17:00:00Z", "Mon, Dec 28"],
    ["Pacific/Honolulu", "2026-12-22T17:00:00Z", "Mon, Dec 28"],
    ["Pacific/Honolulu", "2026-12-29T09:59:00Z", "Mon, Dec 28"],
    // That day is over for the reader, the invitation isn't.
    ["Pacific/Honolulu", "2026-12-29T10:00:00Z", "Tue, Dec 29, 7:00 AM"],
    ["UTC", "2026-12-29T10:00:00Z", "Tue, Dec 29, 5:00 PM"],
    ["Pacific/Kiritimati", "2026-12-28T12:00:00Z", "Wed, Dec 30, 7:00 AM"],
  ])(
    "names the day its email does, and the end itself after it: %s, %s",
    async (zone, now, until) => {
      vi.stubEnv("TZ", zone);
      setToday(now);
      answerDetails(detailsWith({}));
      openPage();

      const note = await screen.findByText(/^Not now keeps it open until/);
      expect(note.textContent?.replace(/\s/g, " ")).toBe(
        `Not now keeps it open until ${until}.`,
      );
    },
  );

  it("puts the organization in place of a sender whose account is gone", async () => {
    answerDetails(detailsWith({ invited_by: null }));
    openPage();

    await heading("Join Acme Inc?");
    expect(screen.getByText("Acme Inc")).toBeDefined();
    expect(screen.getByText("invited you as a member")).toBeDefined();
  });

  it("joins, welcomes them, and opens the organization", async () => {
    answerDetails(detailsWith({}));
    const joined = mockCompany();
    openPage();
    await heading("Join Acme Inc?");
    await userEvent.click(button("Join Acme Inc"));

    expect(await heading("You're in Acme Inc")).toBeDefined();
    expect(joined).toHaveBeenCalledWith(TOKEN);
    expect(
      screen.getByText("Jane Doe invited you. You're a member."),
    ).toBeDefined();
    expect(await screen.findByText("Jane and Olga")).toBeDefined();
    expect(button("See Design")).toBeDefined();
    expect(mockReplace).not.toHaveBeenCalled();

    await userEvent.click(button("Open Acme Inc"));
    await waitFor(() => expect(mockReplace).toHaveBeenCalledWith("/home"));
    expect(useOrgTeamStore.getState().activeOrgID).toBe("org-acme");
  });

  it("tells a new account about the questions before Home", async () => {
    answerDetails(detailsWith({}));
    mockCompany({ isOnboarded: false });
    openPage();
    await heading("Join Acme Inc?");
    await userEvent.click(button("Join Acme Inc"));

    await userEvent.click(
      await screen.findByRole("button", { name: "Continue" }),
    );
    expect(
      screen.getByText(
        "A few questions first, so Otto knows your work. Then you're in Acme Inc.",
      ),
    ).toBeDefined();
    expect(screen.queryByRole("button", { name: "See Design" })).toBeNull();
    await waitFor(() =>
      expect(useOrgTeamStore.getState().activeOrgID).toBe("org-acme"),
    );
  });

  it("goes Home on Not now, with nothing answered", async () => {
    answerDetails(detailsWith({}));
    openPage();
    await heading("Join Acme Inc?");
    await userEvent.click(button("Not now"));

    expect(mockPush).toHaveBeenCalledWith("/home");
  });

  it("asks before it declines, then says so", async () => {
    answerDetails(detailsWith({}));
    const declined = vi.fn();
    server.use(
      http.post(DECLINE_PATH, ({ params }) => {
        declined(params.token);
        return new HttpResponse(null, { status: 204 });
      }),
    );
    openPage();
    await heading("Join Acme Inc?");
    await userEvent.click(button("Decline instead"));
    expect(declined).not.toHaveBeenCalled();
    await userEvent.click(button("Decline"));

    expect(await heading("Invitation declined")).toBeDefined();
    expect(declined).toHaveBeenCalledWith(TOKEN);
    expect(useOrgTeamStore.getState().activeOrgID).toBe("org-personal");
  });

  it("keeps both buttons and gives the server's reason when joining is refused", async () => {
    const reason = "Invitation is no longer available";
    answerDetails(detailsWith({}));
    refuseJoining(reason);
    openPage();
    await heading("Join Acme Inc?");
    await userEvent.click(button("Join Acme Inc"));

    expect((await screen.findByRole("alert")).textContent).toBe(reason);
    expect(button("Join Acme Inc")).toBeDefined();
    expect(button("Not now")).toBeDefined();
  });

  it.each([
    [
      "no_plan",
      "Jane Doe",
      "Acme Inc can't take new members right now. Ask Jane Doe.",
    ],
    [
      "no_plan",
      null,
      "Acme Inc can't take new members right now. Ask the person who invited you.",
    ],
    [
      "no_free_seat",
      "Jane Doe",
      "Acme Inc has no free seat right now. Ask Jane Doe to make room, then try again.",
    ],
    [
      "no_free_seat",
      null,
      "Acme Inc has no free seat right now. Ask the person who invited you to make room, then try again.",
    ],
  ] as const)(
    "says who can help when joining meets %s, invited by %s",
    async (code, invited_by, words) => {
      answerDetails(detailsWith({ invited_by }));
      refuseJoining("Written for whoever invites.", 409, code);
      openPage();
      await heading("Join Acme Inc?");
      await userEvent.click(button("Join Acme Inc"));

      expect((await screen.findByRole("alert")).textContent).toBe(words);
      expect(button("Join Acme Inc")).toBeDefined();
    },
  );
});

describe("one step before someone with a role joins", () => {
  let isConfirmed: boolean;

  beforeEach(() => {
    isConfirmed = false;
    server.use(
      http.get("*/api/auth/get-session", ({ request }) => {
        const isFresh =
          new URL(request.url).searchParams.get("disableCookieCache") ===
          "true";
        return HttpResponse.json({
          session: { id: "session-sam" },
          user: {
            id: "user-sam",
            email: "sam@example.com",
            emailVerified: isFresh && isConfirmed,
          },
        });
      }),
    );
  });

  function comeBack() {
    act(() => {
      document.dispatchEvent(new Event("visibilitychange", { bubbles: true }));
    });
  }

  async function sendTheLink() {
    server.use(
      http.post("*/api/auth/send-verification-email", () =>
        HttpResponse.json({ status: true }),
      ),
    );
    await heading("One step before you join Acme Inc");
    await userEvent.click(button("Email me a link"));
    await screen.findByRole("button", { name: "I've confirmed my address" });
  }

  it("asks the question once the link was opened, whatever this browser still remembers", async () => {
    isConfirmed = true;
    signIn("sam@example.com", false);
    answerDetails(detailsWith({ is_admin: true }));
    openPage();

    expect(await heading("Join Acme Inc?")).toBeDefined();
    expect(screen.queryByText(/One step before/)).toBeNull();
  });

  it("moves on when they come back from confirming in another tab", async () => {
    signIn("sam@example.com", false);
    answerDetails(detailsWith({ is_admin: true }));
    openPage();
    await sendTheLink();

    isConfirmed = true;
    comeBack();

    expect(await heading("Join Acme Inc?")).toBeDefined();
  });

  it("takes their word for it only when the server agrees", async () => {
    signIn("sam@example.com", false);
    answerDetails(detailsWith({ is_admin: true }));
    openPage();
    await sendTheLink();

    await userEvent.click(button("I've confirmed my address"));
    await waitFor(() =>
      expect(mockToast).toHaveBeenCalledWith(
        expect.objectContaining({
          title: "Your address isn't confirmed yet",
        }),
      ),
    );
    expect(screen.queryByRole("button", { name: "Join Acme Inc" })).toBeNull();

    isConfirmed = true;
    await userEvent.click(button("I've confirmed my address"));
    expect(await heading("Join Acme Inc?")).toBeDefined();
  });

  it("still opens when the address can't be checked, and keeps its place while it checks again", async () => {
    let answer = Promise.resolve();
    server.use(
      http.get("*/api/auth/get-session", async () => {
        await answer;
        return HttpResponse.json({ message: "Down" }, { status: 500 });
      }),
    );
    signIn("sam@example.com", false);
    answerDetails(detailsWith({ is_admin: true }));
    openPage();
    await sendTheLink();

    let finish = () => {};
    answer = new Promise((resolve) => {
      finish = resolve;
    });
    onTestFinished(() => finish());
    await userEvent.click(button("I've confirmed my address"));
    await waitFor(() =>
      expect(button("I've confirmed my address").hasAttribute("disabled")).toBe(
        true,
      ),
    );
    finish();

    await waitFor(() =>
      expect(mockToast).toHaveBeenCalledWith(
        expect.objectContaining({ title: "We couldn't check your address" }),
      ),
    );
    expect(button("I've confirmed my address")).toBeDefined();
  });

  it.each([
    [
      { is_admin: true },
      "Admins manage people and teams, so first we check that sam@example.com is yours.",
      /make you an admin after/,
    ],
    [
      { is_billing_manager: true },
      "Billing managers see the plan and spend, so first we check that sam@example.com is yours.",
      /make you a billing manager after/,
    ],
    [
      { is_admin: true, is_billing_manager: true },
      "Admins and billing managers manage people and money, so first we check that sam@example.com is yours.",
      /make you an admin and billing manager after/,
    ],
  ])("comes before the question: %o", async (role, reason, wayRound) => {
    signIn("sam@example.com", false);
    answerDetails(detailsWith(role));
    openPage();

    expect(await heading("One step before you join Acme Inc")).toBeDefined();
    expect(screen.getByText(reason)).toBeDefined();
    expect(screen.getByText(wayRound).textContent).toContain(
      "Ask Jane Doe to invite you as a member",
    );
    expect(screen.queryByRole("button", { name: "Join Acme Inc" })).toBeNull();
  });

  it("emails a link that comes back here", async () => {
    signIn("sam@example.com", false);
    answerDetails(detailsWith({ is_admin: true }));
    const asked = vi.fn();
    server.use(
      http.post("*/api/auth/send-verification-email", async ({ request }) => {
        asked(await request.json());
        return HttpResponse.json({ status: true });
      }),
    );
    openPage();
    await heading("One step before you join Acme Inc");
    vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout"] });
    onTestFinished(() => void vi.useRealTimers());
    fireEvent.click(button("Email me a link"));

    // Vitest's own wait, as Testing Library's needs a clock that runs.
    await vi.waitFor(
      () => expect(button("Resend email in 60s")).toBeDefined(),
      { interval: 0, timeout: 5_000 },
    );
    // The test DOM reads the possible line break after the @ as a space.
    expect(
      screen.getByRole("heading", { name: /^Check sam@ ?example\.com$/ }),
    ).toBeDefined();
    // The countdown starts once React has settled.
    await act(async () => {});
    act(() => void vi.advanceTimersByTime(1_000));
    expect(button("Resend email in 59s")).toBeDefined();
    expect(asked).toHaveBeenCalledWith({
      email: "sam@example.com",
      callbackURL: `/auth/callback?method=email&next=${encodeURIComponent(`/org/invite/${TOKEN}`)}`,
    });
  });

  it("is not asked of a plain member", async () => {
    signIn("sam@example.com", false);
    answerDetails(detailsWith({}));
    openPage();

    expect(await heading("Join Acme Inc?")).toBeDefined();
  });

  it("shows the step when the server refuses an address the session calls confirmed, until they come back from it", async () => {
    isConfirmed = true;
    answerDetails(detailsWith({ is_admin: true }));
    refuseJoining(
      "Verify your email address to accept an invitation that makes you an admin or billing manager.",
      403,
      "email_not_proven",
    );
    openPage();
    await heading("Join Acme Inc?");
    await userEvent.click(button("Join Acme Inc"));

    expect(await heading("One step before you join Acme Inc")).toBeDefined();
    expect(button("Email me a link")).toBeDefined();

    comeBack();
    expect(await heading("Join Acme Inc?")).toBeDefined();
    expect(screen.queryByRole("alert")).toBeNull();
  });

  it("follows when only the server knows the address isn't confirmed", async () => {
    answerDetails(detailsWith({ is_admin: true }));
    refuseJoining(
      "Verify your email address to accept an invitation that makes you an admin or billing manager.",
      403,
    );
    openPage();
    await heading("Join Acme Inc?");
    await userEvent.click(button("Join Acme Inc"));

    expect(await heading("One step before you join Acme Inc")).toBeDefined();
  });
});

describe("the page when the invitation can't be answered", () => {
  it("tells another account where the invitation went, and lets it switch", async () => {
    signIn("bob@other.test");
    // All the server tells an account the invitation wasn't sent to.
    answerDetails(detailsWith(ANOTHER_ACCOUNTS_VIEW));
    mockLogOut.mockResolvedValue(undefined);
    openPage();

    expect(
      (await screen.findByText(/^This invitation is for/)).textContent,
    ).toBe("This invitation is for s•••@example.com");
    expect(
      screen.getByText("An invitation to join").nextElementSibling?.textContent,
    ).toBe("Acme Inc");
    expect(screen.getByText(/^You're signed in as/).textContent).toBe(
      "You're signed in as bob@other.test, so it won't open from here.",
    );
    fireEvent.click(button("Switch to s•••@example.com"));

    await waitFor(() =>
      expect(window.location.href).toBe(
        `/login?next=${encodeURIComponent(`/org/invite/${TOKEN}`)}`,
      ),
    );
    expect(mockLogOut).toHaveBeenCalled();
  });

  it("keeps a long address off the button", async () => {
    signIn("bob@other.test");
    answerDetails(
      detailsWith({
        ...ANOTHER_ACCOUNTS_VIEW,
        email: "s•••@northwind-trading-logistics.com",
      }),
    );
    openPage();

    expect(
      await screen.findByRole("button", { name: "Switch account" }),
    ).toBeDefined();
  });

  it("offers a member their organization instead of an invitation to it", async () => {
    answerDetails(detailsWith({ status: "accepted", is_member: true }));
    openPage();

    expect(await heading("You're already in Acme Inc")).toBeDefined();
    expect(button("Open Acme Inc")).toBeDefined();
  });

  it.each([
    [
      "Jane Doe",
      /Ask Jane Doe to send a new one/,
      "Hi Jane Doe, my invitation to Acme Inc on AutoGPT ran out. Could you send a new one to sam@example.com?",
    ],
    [
      null,
      /Ask the person who invited you to send a new one/,
      "Hi, my invitation to Acme Inc on AutoGPT ran out. Could you send a new one to sam@example.com?",
    ],
  ])(
    "gives the message to send when it ran out, sender %s",
    async (invited_by, advice, message) => {
      answerDetails(detailsWith({ status: "expired", invited_by }));
      const user = userEvent.setup();
      openPage();

      expect(
        await heading("This invitation ended on Tue, Dec 29"),
      ).toBeDefined();
      expect(screen.getByText(advice)).toBeDefined();
      await user.click(button("Copy the message"));
      expect(
        await screen.findByRole("button", { name: "Copied" }),
      ).toBeDefined();
      expect(await navigator.clipboard.readText()).toBe(message);
    },
  );

  it.each([
    [
      "revoked or declined",
      detailsWith({ status: "revoked" }),
      "This invitation is no longer valid",
      /was withdrawn or declined\. Ask Jane Doe/,
    ],
    [
      "already used",
      detailsWith({ status: "accepted" }),
      "This invitation has already been used",
      /To join Acme Inc, ask for a new invitation\./,
    ],
    [
      "replaced or unknown",
      () =>
        HttpResponse.json({ detail: "Invitation not found" }, { status: 404 }),
      "This invitation link doesn't work",
      /replaced by a newer invitation/,
    ],
    [
      "closed to new members",
      () =>
        HttpResponse.json(
          {
            detail:
              "This organization can't take new members right now. Ask the person who invited you.",
          },
          { status: 403 },
        ),
      "You can't join this organization right now",
      /can't take new members right now/,
    ],
  ])(
    "explains an invitation that is %s, with no way to accept it",
    async (_case, respond, title, message) => {
      answerDetails(respond);
      openPage();

      expect(await heading(title)).toBeDefined();
      expect(screen.getByText(message)).toBeDefined();
      expect(screen.getByRole("link", { name: "Go to AutoGPT" })).toBeDefined();
      expect(screen.queryByRole("button", { name: /^Join/ })).toBeNull();
    },
  );

  it("can try again after a failed load", async () => {
    let isDown = true;
    answerDetails(() =>
      isDown
        ? HttpResponse.json({ detail: "Down" }, { status: 500 })
        : detailsWith({})(),
    );
    openPage();
    await heading("We couldn't load this invitation");
    isDown = false;
    await userEvent.click(button("Try again"));

    expect(await heading("Join Acme Inc?")).toBeDefined();
  });
});

describe("a link that was replaced while an invitation waits", () => {
  // In the app, a change of the address cancels the way Home. The stand-in
  // for the router can't show that; the organizations journey does.
  async function expectAddressKept() {
    await act(() => new Promise((resolve) => setTimeout(resolve, 200)));
    expect(addressChanged).not.toHaveBeenCalled();
  }

  beforeEach(() => {
    answerDetails(() =>
      HttpResponse.json({ detail: "Invitation not found" }, { status: 404 }),
    );
  });

  it("offers the one that waits, and answers it here", async () => {
    mockWaiting([WAITING]);
    mockCompany();
    const accepted = vi.fn();
    server.use(
      http.post(
        "/api/proxy/api/invitations/by-id/:invitationId/accept",
        ({ params }) => {
          accepted(params.invitationId);
          mockWaiting([]);
          return HttpResponse.json({
            orgId: "org-acme",
            message: "Invitation accepted",
          });
        },
      ),
    );
    openPage();

    await heading("This link doesn't work, but an invitation is waiting");
    expect(screen.getByText("Acme Inc invited you")).toBeDefined();
    await userEvent.click(button("Join Acme Inc"));
    const sheet = await screen.findByRole("dialog", { name: "Join Acme Inc?" });
    expect(accepted).not.toHaveBeenCalled();
    await userEvent.click(
      within(sheet).getByRole("button", { name: "Join Acme Inc" }),
    );

    await within(sheet).findByRole("heading", { name: "You're in Acme Inc" });
    expect(accepted).toHaveBeenCalledWith(WAITING.id);
    addressChanged.mockClear();
    await userEvent.click(within(sheet).getByRole("button", { name: "Close" }));
    expect(mockPush).toHaveBeenCalledWith("/home");
    await expectAddressKept();
  });

  it("goes Home after the last one is declined", async () => {
    mockWaiting([WAITING]);
    server.use(
      http.post(
        "/api/proxy/api/invitations/by-id/:invitationId/decline",
        () => {
          mockWaiting([]);
          return new HttpResponse(null, { status: 204 });
        },
      ),
    );
    openPage();
    await heading("This link doesn't work, but an invitation is waiting");
    await userEvent.click(button("Join Acme Inc"));
    const sheet = await screen.findByRole("dialog", { name: "Join Acme Inc?" });
    await userEvent.click(
      within(sheet).getByRole("button", { name: "Decline instead" }),
    );
    addressChanged.mockClear();
    await userEvent.click(
      within(sheet).getByRole("button", { name: "Decline" }),
    );

    await waitFor(() => expect(mockPush).toHaveBeenCalledWith("/home"));
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    await expectAddressKept();
  });

  it("counts several", async () => {
    mockWaiting([
      WAITING,
      { ...WAITING, id: "inv-2", org_id: "org-2", org_name: "Northwind" },
    ]);
    openPage();

    expect(
      await heading("This link doesn't work, but 2 invitations are waiting"),
    ).toBeDefined();
    expect(screen.getAllByRole("listitem")).toHaveLength(2);
  });
});
