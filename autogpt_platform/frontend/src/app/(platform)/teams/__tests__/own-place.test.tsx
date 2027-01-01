import { QueryClient } from "@tanstack/react-query";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { getGetV2ListPendingInvitationsForCurrentUserQueryKey } from "@/app/api/__generated__/endpoints/invitations/invitations";
import {
  getGetV2ListPendingInvitationsForCurrentUserMockHandler,
  getPostV2DeclineInvitationByIdMockHandler,
} from "@/app/api/__generated__/endpoints/invitations/invitations.msw";
import {
  getGetV2GetPersonalOrganizationContextMockHandler,
  getGetV2GetPersonalOrganizationContextResponseMock,
  getGetV2ListOrganizationMembersMockHandler,
} from "@/app/api/__generated__/endpoints/orgs/orgs.msw";
import { getGetPlatformConfigMockHandler } from "@/app/api/__generated__/endpoints/platform-config/platform-config.msw";
import type { UserInvitationResponse } from "@/app/api/__generated__/models/userInvitationResponse";
import { Toaster } from "@/components/molecules/Toast/toaster";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import { server } from "@/mocks/mock-server";
import {
  type Org,
  type Team,
  useOrgTeamStore,
} from "@/services/org-team/store";
import {
  act,
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";
import { toast as sonner } from "sonner";

import TeamExpertPage from "../[teamId]/experts/[expertId]/page";
import TeamPlacePage from "../[teamId]/page";
import AllTeamsPage from "../page";
import { DESIGN, GENERAL } from "./fixtures";

const route = vi.hoisted(() => ({
  teamId: "team-design",
  search: "",
  replace: vi.fn(),
  push: vi.fn(),
}));

vi.mock("next/navigation", async (importOriginal) => {
  const actual = await importOriginal<typeof import("next/navigation")>();
  return {
    ...actual,
    useParams: () => ({ teamId: route.teamId, expertId: "maria" }),
    useRouter: () => ({
      push: route.push,
      replace: route.replace,
      prefetch: vi.fn(),
    }),
    usePathname: () => "/teams",
    useSearchParams: () => new URLSearchParams(route.search),
    notFound: () => {
      throw new Error("NEXT_NOT_FOUND");
    },
  };
});

// Its two retries take their time; a test about their end says it itself.
const payment = vi.hoisted(() => ({
  current: null as null | Record<string, boolean>,
}));
vi.mock("@/hooks/usePlatformPayment", async (importOriginal) => {
  const actual =
    await importOriginal<typeof import("@/hooks/usePlatformPayment")>();
  return {
    usePlatformPayment: () => {
      const answer = actual.usePlatformPayment();
      return payment.current ?? answer;
    },
  };
});

const ACME: Org = {
  id: "org-acme",
  name: "Acme",
  slug: "acme",
  avatarUrl: null,
  isPersonal: false,
  memberCount: 12,
};
const NORTHWIND: Org = {
  ...ACME,
  id: "org-northwind",
  name: "Northwind",
  memberCount: 7,
};
const OWN: Org = {
  ...ACME,
  id: "org-own",
  name: "sam's organization",
  isPersonal: true,
  memberCount: 1,
};
const INVITATION: UserInvitationResponse = {
  id: "inv-acme",
  org_id: ACME.id,
  org_name: "Acme",
  org_slug: "acme",
  is_admin: false,
  is_billing_manager: false,
  expires_at: new Date("2026-12-29T17:00:00Z"),
  created_at: new Date("2026-12-22T17:00:00Z"),
};
const JUST_YOU_HERE =
  "Teams are part of an organization. Right now it's just you here.";
const IN_YOUR_ACCOUNT =
  "Teams are part of an organization. Right now you're in your personal account, where it's just you.";

interface World {
  organizations?: Org[];
  invitations?: UserInvitationResponse[];
  canCreate?: boolean;
  isPlanReady?: boolean;
  hasPayments?: boolean;
}

function inOwnPlace({
  organizations = [],
  invitations = [],
  canCreate = false,
  isPlanReady = false,
  hasPayments = true,
}: World = {}) {
  useOrgTeamStore.setState({
    activeOrgID: OWN.id,
    activeTeamID: null,
    orgs: [OWN, ...organizations],
    teams: [],
    isLoaded: true,
  });
  server.use(
    getGetPlatformConfigMockHandler({ payment_enabled: hasPayments }),
    getGetV2ListPendingInvitationsForCurrentUserMockHandler(() => invitations),
    getGetV2ListOrganizationMembersMockHandler([]),
    getGetV2GetPersonalOrganizationContextMockHandler(
      getGetV2GetPersonalOrganizationContextResponseMock({
        can_create_organization: canCreate,
        team_plan_ready: isPlanReady,
        team_plan_organization_name: null,
        team_plan_about: null,
        // As the server does: there whenever a plan is.
        team_plan_terms: isPlanReady
          ? {
              tier: "BUSINESS",
              seats: 15,
              ends_at: null,
              credits: 0,
              version: "as-shown",
            }
          : null,
      }),
    ),
  );
}

// The teams each organization lists for the person: the one in the address is
// among those of `organizationID`.
function teamIsIn(organizationID: string | null, name = DESIGN.name) {
  const asked: string[] = [];
  server.use(
    http.get("*/api/orgs/:orgId/workspaces", ({ params }) => {
      asked.push(String(params.orgId));
      const teams = [{ ...GENERAL, org_id: params.orgId }];
      return HttpResponse.json(
        params.orgId === organizationID
          ? [...teams, { ...DESIGN, name, org_id: organizationID }]
          : teams,
      );
    }),
    http.get("*/api/orgs/:orgId/workspaces/:teamId", ({ params }) => {
      asked.push(`${params.teamId} by its id`);
      return HttpResponse.json({ detail: "Not found" }, { status: 404 });
    }),
  );
  return asked;
}

function asksAgainAtOnce() {
  return new QueryClient({
    defaultOptions: { queries: { retry: false, retryDelay: 0 } },
  });
}

// What the provider does once the page that was asked for is there.
function arrive(teams: Team[] = []) {
  act(() =>
    useOrgTeamStore.setState({ teams, isLoaded: true, leavingPath: null }),
  );
}

beforeEach(() => {
  vi.useFakeTimers({
    toFake: ["Date"],
    now: new Date("2026-12-22T17:00:00Z"),
  });
  process.env.NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS = "true";
  route.search = "";
  route.teamId = DESIGN.id;
  payment.current = null;
  window.history.replaceState(null, "", "/teams");
  useAuthStore.setState({
    user: {
      id: "user-sam",
      email: "sam@acme.com",
      user_metadata: { name: "Sam Okafor" },
    },
    hasLoadedUser: true,
    isUserLoading: false,
  });
});

afterEach(() => {
  vi.useRealTimers();
  delete process.env.NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS;
  sonner.dismiss();
  vi.clearAllMocks();
  useAuthStore.setState({ user: null });
  window.history.replaceState(null, "", "/");
});

describe("All teams in your own place", () => {
  it("says where teams are, and switches there", async () => {
    inOwnPlace({ organizations: [ACME], canCreate: true });
    render(
      <>
        <AllTeamsPage />
        <Toaster />
      </>,
    );

    expect(await screen.findByText(IN_YOUR_ACCOUNT)).toBeDefined();
    const row = await screen.findByRole("listitem");
    expect(within(row).getByText("12 members")).toBeDefined();
    expect(screen.queryByText("Ask for a team plan")).toBeNull();
    const button = within(row).getByRole("button", { name: "Switch to Acme" });
    expect(button.textContent).toBe("Switch to Acme");
    await userEvent.click(button);

    expect(route.replace).toHaveBeenCalledWith("/home");
    expect(useOrgTeamStore.getState().activeOrgID).toBe(ACME.id);
    arrive();
    expect(await screen.findByText("You're in Acme now")).toBeDefined();
    await userEvent.click(
      screen.getByRole("button", { name: "Open All teams" }),
    );
    expect(route.push).toHaveBeenCalledWith("/teams");
  });

  it.each([
    ["two organizations", [ACME, NORTHWIND]],
    [
      "a name too long for a button",
      [{ ...ACME, name: "Northwind Research and Development Group" }],
    ],
  ])("has a plain Switch for %s", async (_, organizations) => {
    inOwnPlace({ organizations });
    render(<AllTeamsPage />);

    for (const { name } of organizations) {
      const button = await screen.findByRole("button", {
        name: `Switch to ${name}`,
      });
      expect(button.textContent).toBe("Switch");
    }
  });

  it("puts an invitation first, which opens its sheet on Home", async () => {
    inOwnPlace({
      organizations: [NORTHWIND],
      invitations: [INVITATION],
      canCreate: true,
    });
    render(<AllTeamsPage />);

    const join = await screen.findByRole("link", { name: "Join Acme" });
    expect(join.getAttribute("href")).toBe("/home?invitation=inv-acme");
    const [first, second] = screen.getAllByRole("listitem");
    expect(within(first).getByText("Acme invited you")).toBeDefined();
    // The day stays on one line with its "until".
    expect(
      within(first).getByText("As a member · until Mon, Dec 28").textContent,
    ).toBe("As a member · until\u00a0Mon,\u00a0Dec\u00a028");
    expect(within(second).getByText("Northwind")).toBeDefined();
  });

  it("asks before it declines an invitation", async () => {
    let invitations = [INVITATION];
    const declined: string[] = [];
    inOwnPlace();
    server.use(
      getGetV2ListPendingInvitationsForCurrentUserMockHandler(
        () => invitations,
      ),
      getPostV2DeclineInvitationByIdMockHandler(({ params }) => {
        declined.push(String(params.invitationId));
        invitations = [];
      }),
    );
    render(
      <>
        <AllTeamsPage />
        <Toaster />
      </>,
    );
    const ask = { name: "Decline the invitation to Acme" };

    await userEvent.click(await screen.findByRole("button", ask));
    await userEvent.click(screen.getByRole("button", { name: "Keep it" }));
    expect(document.activeElement).toBe(screen.getByRole("button", ask));
    expect(declined).toEqual([]);

    await userEvent.click(screen.getByRole("button", ask));
    await userEvent.click(screen.getByRole("button", { name: "Decline" }));
    expect(
      await screen.findByText("Invitation to Acme declined"),
    ).toBeDefined();
    expect(declined).toEqual(["inv-acme"]);
    expect(await screen.findByText("Ask for a team plan")).toBeDefined();
  });

  it("takes a declined invitation away though the list can't be read again", async () => {
    inOwnPlace({ invitations: [INVITATION] });
    server.use(getPostV2DeclineInvitationByIdMockHandler());
    render(<AllTeamsPage />);
    await userEvent.click(
      await screen.findByRole("button", {
        name: "Decline the invitation to Acme",
      }),
    );
    server.use(
      http.get("*/api/invitations/pending", () =>
        HttpResponse.json({ detail: "error" }, { status: 500 }),
      ),
    );
    await userEvent.click(screen.getByRole("button", { name: "Decline" }));

    await waitFor(() =>
      expect(screen.queryByText("Acme invited you")).toBeNull(),
    );
  });

  it("says why an invitation couldn't be declined, and keeps it", async () => {
    inOwnPlace({ invitations: [INVITATION] });
    server.use(
      http.post("*/api/invitations/*/decline", () =>
        HttpResponse.json({ detail: "Try again later." }, { status: 503 }),
      ),
    );
    render(<AllTeamsPage />);

    await userEvent.click(
      await screen.findByRole("button", {
        name: "Decline the invitation to Acme",
      }),
    );
    await userEvent.click(screen.getByRole("button", { name: "Decline" }));

    expect(await screen.findByRole("alert")).toBeDefined();
    expect(screen.getByRole("link", { name: "Join Acme" })).toBeDefined();
  });

  it("without payments, points somebody who may not create one to Home", async () => {
    inOwnPlace({ hasPayments: false });
    render(<AllTeamsPage />);

    const home = await screen.findByRole("link", { name: "Go to Home" });
    expect(home.getAttribute("href")).toBe("/home");
    expect(screen.getByText(JUST_YOU_HERE)).toBeDefined();
    expect(screen.queryByRole("list")).toBeNull();
  });

  it("lets anybody in no organization ask for a team plan", async () => {
    inOwnPlace();
    render(<AllTeamsPage />);

    const ask = await screen.findByRole("button", {
      name: /^Ask for a team plan/,
    });
    expect(ask.textContent).toContain(
      "To work with other people. We set it up with you.",
    );
    await userEvent.click(ask);

    expect(
      await screen.findByRole("dialog", {
        name: "No team plan is set up for you yet",
      }),
    ).toBeDefined();
  });

  it("offers to create an organization on a server without payments", async () => {
    inOwnPlace({ canCreate: true, hasPayments: false });
    render(<AllTeamsPage />);

    await userEvent.click(
      await screen.findByRole("button", { name: "Create organization" }),
    );

    expect(
      await screen.findByRole("dialog", { name: "Create organization" }),
    ).toBeDefined();
  });

  it("lets them ask too when it can't be read whether payments are on", async () => {
    payment.current = {
      isPaymentEnabled: false,
      isResolved: true,
      isPending: false,
      isError: true,
    };
    inOwnPlace();
    render(<AllTeamsPage />);
    await userEvent.click(
      await screen.findByRole("button", { name: /^Ask for a team plan/ }),
    );

    expect(
      await screen.findByRole("dialog", {
        name: "No team plan is set up for you yet",
      }),
    ).toBeDefined();
    expect(screen.queryByRole("link", { name: "Go to Home" })).toBeNull();
  });

  it("keeps the dialog open while the row that opened it goes", async () => {
    inOwnPlace({ canCreate: true });
    const queryClient = asksAgainAtOnce();
    render(<AllTeamsPage />, { queryClient });
    await userEvent.click(
      await screen.findByRole("button", { name: /^Ask for a team plan/ }),
    );
    const company =
      await screen.findByLabelText<HTMLInputElement>("Company name");
    await userEvent.type(company, "Acme Labs");

    server.use(
      getGetV2ListPendingInvitationsForCurrentUserMockHandler([INVITATION]),
    );
    await queryClient.invalidateQueries({
      queryKey: getGetV2ListPendingInvitationsForCurrentUserQueryKey(),
    });

    expect(await screen.findByText("Acme invited you")).toBeDefined();
    expect(screen.queryByText("Ask for a team plan")).toBeNull();
    expect(screen.getByLabelText<HTMLInputElement>("Company name").value).toBe(
      "Acme Labs",
    );
  });

  it("has a team plan that waits after the invitations and before the organizations", async () => {
    inOwnPlace({
      organizations: [NORTHWIND],
      invitations: [INVITATION],
      isPlanReady: true,
    });
    render(<AllTeamsPage />);

    await screen.findByText("Your team plan is ready.");
    const rows = screen.getAllByRole("listitem");
    expect(rows).toHaveLength(3);
    expect(within(rows[0]).getByText("Acme invited you")).toBeDefined();
    expect(within(rows[2]).getByText("Northwind")).toBeDefined();
    await userEvent.click(
      within(rows[1]).getByRole("button", { name: "Create organization" }),
    );

    expect(
      await screen.findByRole("dialog", {
        name: "One invitation is waiting for you",
      }),
    ).toBeDefined();
  });

  it("offers to try again when the organizations couldn't be read", async () => {
    inOwnPlace();
    useOrgTeamStore.setState({ activeOrgID: null, orgs: [] });
    const { lookupRetries } = useOrgTeamStore.getState();
    render(<AllTeamsPage />);

    await userEvent.click(screen.getByRole("button", { name: "Try Again" }));
    expect(useOrgTeamStore.getState().lookupRetries).toBe(lookupRetries + 1);
  });

  it("offers to try again when the server can't say whose personal organization is open", async () => {
    inOwnPlace({
      organizations: [{ ...OWN, id: "org-theirs", name: "Priya's" }],
    });
    render(<AllTeamsPage />);
    act(() => useOrgTeamStore.getState().stopAwaitingPersonalOrg());

    await userEvent.click(screen.getByRole("button", { name: "Try Again" }));

    // The provider asks again for whoever misses it.
    expect(useOrgTeamStore.getState().missesPersonalOrg).toBe(true);
    expect(screen.queryByRole("button", { name: "Try Again" })).toBeNull();
    act(() => useOrgTeamStore.getState().setPersonalOrgID(OWN.id));
    expect(await screen.findByRole("heading", { name: "Teams" })).toBeDefined();
  });

  it("waits, and asks, while it isn't known whose personal organization is open", () => {
    inOwnPlace({
      organizations: [{ ...OWN, id: "org-theirs", name: "Priya's" }],
    });
    render(<AllTeamsPage />);

    expect(screen.queryByRole("heading", { name: "Teams" })).toBeNull();
    expect(screen.queryByRole("button")).toBeNull();
    expect(useOrgTeamStore.getState().missesPersonalOrg).toBe(true);
  });
});

describe("A team's address in your own place", () => {
  it("finds the team's organization, and switches there to open it", async () => {
    inOwnPlace({ organizations: [NORTHWIND, ACME] });
    const asked = teamIsIn(ACME.id);
    window.history.replaceState(null, "", `/teams/${DESIGN.id}`);
    render(
      <>
        <TeamPlacePage />
        <Toaster />
      </>,
    );

    expect(
      await screen.findByRole("heading", { name: "Design is a team in Acme" }),
    ).toBeDefined();
    expect(
      screen.getByText("Signed in as sam@acme.com, in your personal account."),
    ).toBeDefined();
    expect(new Set(asked)).toEqual(new Set([NORTHWIND.id, ACME.id]));
    await userEvent.click(
      screen.getByRole("button", { name: "Switch to Acme and open Design" }),
    );

    expect(route.replace).toHaveBeenCalledWith(`/teams/${DESIGN.id}`);
    expect(route.replace).not.toHaveBeenCalledWith("/home");
    expect(useOrgTeamStore.getState().activeOrgID).toBe(ACME.id);
    // With a team there, a switch to Home would say where new work goes.
    arrive([
      {
        id: DESIGN.id,
        name: DESIGN.name,
        slug: DESIGN.slug,
        isDefault: false,
        joinPolicy: DESIGN.join_policy,
        orgId: ACME.id,
      },
    ]);
    expect(await screen.findByText("You're in Acme now")).toBeDefined();
    expect(screen.queryByText(/New work belongs/)).toBeNull();
  });

  it("keeps the tab the address names", async () => {
    route.search = "tab=members";
    inOwnPlace({ organizations: [ACME] });
    teamIsIn(ACME.id);
    window.history.replaceState(null, "", `/teams/${DESIGN.id}?tab=members`);
    render(
      <>
        <TeamPlacePage />
        <Toaster />
      </>,
    );

    await userEvent.click(
      await screen.findByRole("button", {
        name: "Switch to Acme and open Design",
      }),
    );
    expect(route.replace).toHaveBeenCalledWith(
      `/teams/${DESIGN.id}?tab=members`,
    );
    // The page stays, so nothing waits for another one to open.
    expect(useOrgTeamStore.getState().leavingPath).toBeNull();
    arrive();
    expect(await screen.findByText("You're in Acme now")).toBeDefined();
  });

  it("keeps long names off the button", async () => {
    inOwnPlace({ organizations: [ACME] });
    teamIsIn(ACME.id, "Customer Research and Insights");
    render(<TeamPlacePage />);

    expect(
      await screen.findByRole("button", { name: "Switch and open it" }),
    ).toBeDefined();
  });

  it("leads on to the expert whose address it was, on the same tab", async () => {
    route.search = "tab=workflows";
    inOwnPlace({ organizations: [ACME] });
    teamIsIn(ACME.id);
    render(<TeamExpertPage />);

    await userEvent.click(
      await screen.findByRole("button", {
        name: "Switch to Acme and open Design",
      }),
    );
    expect(route.replace).toHaveBeenCalledWith(
      `/teams/${DESIGN.id}/experts/maria?tab=workflows`,
    );
  });

  it("offers to try again when an organization that may have it can't answer", async () => {
    inOwnPlace({ organizations: [NORTHWIND, ACME] });
    let isDown = true;
    server.use(
      http.get("*/api/orgs/:orgId/workspaces", ({ params }) => {
        if (params.orgId !== ACME.id) return HttpResponse.json([]);
        return isDown
          ? HttpResponse.json({ detail: "error" }, { status: 503 })
          : HttpResponse.json([{ ...DESIGN, org_id: ACME.id }]);
      }),
    );
    render(<TeamPlacePage />, { queryClient: asksAgainAtOnce() });

    const again = await screen.findByRole("button", { name: "Try Again" });
    expect(screen.queryByText(IN_YOUR_ACCOUNT)).toBeNull();
    isDown = false;
    await userEvent.click(again);

    expect(
      await screen.findByRole("heading", { name: "Design is a team in Acme" }),
    ).toBeDefined();
  });

  it("isn't in an organization the person has left", async () => {
    inOwnPlace({ organizations: [ACME] });
    server.use(
      http.get("*/api/orgs/:orgId/workspaces", () =>
        HttpResponse.json({ detail: "Not a member" }, { status: 403 }),
      ),
    );
    render(<TeamPlacePage />);

    expect(await screen.findByText(IN_YOUR_ACCOUNT)).toBeDefined();
  });

  it("is the Teams page when none of them has the team", async () => {
    inOwnPlace({ organizations: [ACME] });
    teamIsIn(null);
    render(<TeamPlacePage />);

    expect(
      screen.getByRole("status", { name: "Looking for the team" }),
    ).toBeDefined();
    expect(await screen.findByText(IN_YOUR_ACCOUNT)).toBeDefined();
    expect(
      await screen.findByRole("button", { name: "Switch to Acme" }),
    ).toBeDefined();
  });

  it("is the Teams page for somebody in no organization", async () => {
    inOwnPlace();
    const asked = teamIsIn(null);
    render(<TeamPlacePage />);

    expect(await screen.findByText(JUST_YOU_HERE)).toBeDefined();
    expect(asked).toEqual([]);
  });
});
