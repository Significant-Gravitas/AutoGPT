import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import type { InvitationDetailsResponse } from "@/app/api/__generated__/models/invitationDetailsResponse";
import type { OrgResponse } from "@/app/api/__generated__/models/orgResponse";
import { server } from "@/mocks/mock-server";
import { useOrgTeamStore } from "@/services/org-team/store";
import {
  fireEvent,
  render,
  screen,
  waitFor,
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
  is_admin: true,
  is_billing_manager: false,
  expires_at: new Date("2026-12-20T00:00:00Z"),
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
    push: vi.fn(),
    refresh: vi.fn(),
    replace: mockReplace,
  }),
  useSearchParams: () => new URLSearchParams(),
}));

vi.mock("@/lib/auth/hooks/useAuth", () => ({ useAuth: mockUseAuth }));

function signIn(email = "sam@example.com") {
  mockUseAuth.mockReturnValue({
    user: { id: "user-sam", email },
    isLoggedIn: true,
    isUserLoading: false,
    logOut: mockLogOut,
  });
}

function signOut() {
  mockUseAuth.mockReturnValue({
    user: null,
    isLoggedIn: false,
    isUserLoading: false,
    logOut: mockLogOut,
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

const originalLocation = Object.getOwnPropertyDescriptor(window, "location");

afterEach(() => {
  if (originalLocation) {
    Object.defineProperty(window, "location", originalLocation);
  } else {
    Reflect.deleteProperty(window, "location");
  }
});

beforeEach(() => {
  vi.clearAllMocks();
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
      origin: "http://localhost",
    },
  });
});

describe("OrgInvitePage", () => {
  it("sends a signed-out visitor to sign up or sign in, and back here with the link", () => {
    signOut();
    const seen = answerDetails(detailsWith({}));

    render(<OrgInvitePage />);

    expect(
      screen.getByRole("heading", {
        name: "You're invited to an organization",
      }),
    ).toBeDefined();
    const back = encodeURIComponent(`/org/invite/${TOKEN}`);
    expect(
      screen
        .getByRole("link", { name: "Create an account" })
        .getAttribute("href"),
    ).toBe(`/signup?next=${back}`);
    expect(
      screen.getByRole("link", { name: "Sign in" }).getAttribute("href"),
    ).toBe(`/login?next=${back}`);
    expect(seen).not.toHaveBeenCalled();
  });

  it("refuses a malformed link without asking the server", () => {
    mockUseParams.mockReturnValue({ token: "../../api/orgs" });
    const seen = answerDetails(detailsWith({}));

    render(<OrgInvitePage />);

    expect(
      screen.getByRole("heading", {
        name: "This invitation link isn't complete",
      }),
    ).toBeDefined();
    expect(seen).not.toHaveBeenCalled();
  });

  it("shows the invited account the organization, and takes them into it on Accept", async () => {
    answerDetails(detailsWith({}));
    const accepted = vi.fn();
    server.use(
      http.post(ACCEPT_PATH, ({ params }) => {
        accepted(params.token);
        return HttpResponse.json({
          orgId: "org-acme",
          message: "Invitation accepted",
        });
      }),
      http.get(ORGS_PATH, () => HttpResponse.json([ACME])),
    );

    render(<OrgInvitePage />);

    expect(
      await screen.findByRole("heading", { name: "Join Acme Inc" }),
    ).toBeDefined();
    expect(
      screen.getByText(
        "Jane Doe invited you to join Acme Inc on AutoGPT as an admin.",
      ),
    ).toBeDefined();
    expect(screen.getByText("Signed in as sam@example.com")).toBeDefined();
    fireEvent.click(screen.getByRole("button", { name: "Accept invitation" }));

    await waitFor(() => expect(mockReplace).toHaveBeenCalledWith("/home"));
    expect(accepted).toHaveBeenCalledWith(TOKEN);
    expect(useOrgTeamStore.getState().activeOrgID).toBe("org-acme");
    expect(useOrgTeamStore.getState().orgs.map((org) => org.id)).toEqual([
      "org-acme",
    ]);
    expect(mockToast).toHaveBeenCalledWith(
      expect.objectContaining({ title: "You joined Acme Inc" }),
    );
  });

  it("says so when Decline goes through", async () => {
    answerDetails(detailsWith({}));
    const declined = vi.fn();
    server.use(
      http.post(DECLINE_PATH, ({ params }) => {
        declined(params.token);
        return new HttpResponse(null, { status: 204 });
      }),
    );

    render(<OrgInvitePage />);
    fireEvent.click(await screen.findByRole("button", { name: "Decline" }));

    expect(
      await screen.findByRole("heading", { name: "Invitation declined" }),
    ).toBeDefined();
    expect(declined).toHaveBeenCalledWith(TOKEN);
    expect(useOrgTeamStore.getState().activeOrgID).toBe("org-personal");
  });

  it.each([
    {
      reason: "no free seat",
      status: 409,
      refusal:
        "All 3 seats on this organization's plan are taken by members and pending invitations. Ask AutoGPT to add seats, or revoke a pending invitation.",
    },
    {
      reason: "an admin role on an address that isn't verified",
      status: 403,
      refusal:
        "Verify your email address to accept an invitation that makes you an admin or billing manager, or ask whoever invited you to invite you as a member and then give you the role.",
    },
  ])(
    "keeps the invitation on screen with the server's reason when Accept is refused for $reason",
    async ({ status, refusal }) => {
      answerDetails(detailsWith({}));
      server.use(
        http.post(ACCEPT_PATH, () =>
          HttpResponse.json({ detail: refusal }, { status }),
        ),
      );

      render(<OrgInvitePage />);
      fireEvent.click(
        await screen.findByRole("button", { name: "Accept invitation" }),
      );

      expect((await screen.findByRole("alert")).textContent).toBe(refusal);
      expect(
        screen.getByRole("heading", { name: "Join Acme Inc" }),
      ).toBeDefined();
      expect(mockReplace).not.toHaveBeenCalled();
    },
  );

  it("lets someone refused for an unverified address verify it and come back here", async () => {
    answerDetails(detailsWith({}));
    const asked = vi.fn();
    server.use(
      http.post(ACCEPT_PATH, () =>
        HttpResponse.json(
          {
            detail:
              "Verify your email address to accept an invitation that makes you an admin or billing manager.",
          },
          { status: 403 },
        ),
      ),
      http.post("*/api/auth/send-verification-email", async ({ request }) => {
        asked(await request.json());
        return HttpResponse.json({ status: true });
      }),
    );

    render(<OrgInvitePage />);
    const accept = await screen.findByRole("button", {
      name: "Accept invitation",
    });
    expect(
      screen.queryByRole("button", { name: "Verify email address" }),
    ).toBeNull();
    fireEvent.click(accept);
    fireEvent.click(
      await screen.findByRole("button", { name: "Verify email address" }),
    );

    // An account already in use is mailed a link that sets a password instead.
    expect((await screen.findByRole("status")).textContent).toBe(
      "We sent an email to sam@example.com. Open the link in it to verify your address. If it asks for a new password, set one and log in with it. Then come back to this invitation and accept it.",
    );
    expect(asked).toHaveBeenCalledWith({
      email: "sam@example.com",
      callbackURL: `/auth/callback?method=email&next=${encodeURIComponent(`/org/invite/${TOKEN}`)}`,
    });
  });

  it("tells another account where the invitation went, and lets it switch", async () => {
    signIn("bob@other.test");
    // All the server tells an account the invitation wasn't sent to.
    answerDetails(detailsWith(ANOTHER_ACCOUNTS_VIEW));
    mockLogOut.mockResolvedValue(undefined);

    render(<OrgInvitePage />);

    expect(
      await screen.findByRole("heading", {
        name: "This invitation is for another account",
      }),
    ).toBeDefined();
    expect(
      screen.getByText(
        "An invitation to join Acme Inc was sent to s•••@example.com, and you're signed in as bob@other.test.",
      ),
    ).toBeDefined();
    expect(
      screen.getByText(
        "To open it, sign in with the address it was sent to, or create an account with that address.",
      ),
    ).toBeDefined();
    expect(
      screen.queryByRole("button", { name: "Accept invitation" }),
    ).toBeNull();
    fireEvent.click(
      screen.getByRole("button", { name: "Sign in with another account" }),
    );

    await waitFor(() =>
      expect(window.location.href).toBe(
        `/login?next=${encodeURIComponent(`/org/invite/${TOKEN}`)}`,
      ),
    );
    expect(mockLogOut).toHaveBeenCalled();
  });

  it("offers a member their organization instead of an invitation to it", async () => {
    answerDetails(detailsWith({ status: "accepted", is_member: true }));

    render(<OrgInvitePage />);

    expect(
      await screen.findByRole("heading", {
        name: "You're already in Acme Inc",
      }),
    ).toBeDefined();
    expect(screen.getByRole("button", { name: "Open Acme Inc" })).toBeDefined();
  });

  it.each([
    [
      "expired",
      detailsWith({ status: "expired" }),
      "This invitation has expired",
      /Ask Jane Doe to send you a new one\./,
    ],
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
    async (_case, respond, heading, message) => {
      answerDetails(respond);

      render(<OrgInvitePage />);

      expect(
        await screen.findByRole("heading", { name: heading }),
      ).toBeDefined();
      expect(screen.getByText(message)).toBeDefined();
      expect(
        screen.queryByRole("button", { name: "Accept invitation" }),
      ).toBeNull();
    },
  );
});
