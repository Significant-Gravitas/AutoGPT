import { QueryClient } from "@tanstack/react-query";
import { http, HttpResponse } from "msw";
import userEvent from "@testing-library/user-event";
import { NuqsTestingAdapter } from "nuqs/adapters/testing";
import type { ReactNode } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { getGetV2ListPendingInvitationsForCurrentUserMockHandler } from "@/app/api/__generated__/endpoints/invitations/invitations.msw";
import {
  getGetV2ListOrganizationMembersMockHandler,
  getGetV2ListOrganizationMembersMockHandler401,
  getGetV2ListUserOrganizationsMockHandler,
  getGetV2ListWorkspacesMockHandler,
  getGetV2ListWorkspacesMockHandler401,
} from "@/app/api/__generated__/endpoints/orgs/orgs.msw";
import { getGetV2GetOrganizationPlanQueryKey } from "@/app/api/__generated__/endpoints/orgs/orgs";
import type { OrgPlanResponse } from "@/app/api/__generated__/models/orgPlanResponse";
import type { OrgMemberResponse } from "@/app/api/__generated__/models/orgMemberResponse";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import type { InvitationRefusalCode } from "@/app/api/__generated__/models/invitationRefusalCode";
import type { UserInvitationResponse } from "@/app/api/__generated__/models/userInvitationResponse";
import {
  getInvitationHref,
  INVITATION_PARAM,
} from "@/components/contextual/InvitationSheet/helpers";
import { server } from "@/mocks/mock-server";
import { useOrgTeamStore } from "@/services/org-team/store";
import {
  act,
  normalizeWhitespace,
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";

import { CopilotPage } from "../CopilotPage";
import { usePlanCardStore } from "../components/EmptySession/components/HomePlan/planCardStore";

const router = vi.hoisted(() => ({
  push: vi.fn(),
  replace: vi.fn(),
  prefetch: vi.fn(),
}));
vi.mock("next/navigation", () => ({
  useRouter: () => router,
  usePathname: () => "/home",
  useSearchParams: () => new URLSearchParams(),
  useParams: () => ({}),
}));
vi.mock("../CopilotChatHost", () => ({
  CopilotChatHost: () => <div data-testid="chat" />,
}));
vi.mock("../components/NotificationBanner/NotificationBanner", () => ({
  NotificationBanner: () => <div>Turn on notifications</div>,
}));
vi.mock("../components/CopilotModals/CopilotModals", () => ({
  CopilotModals: () => null,
}));
vi.mock("../components/FileDropZone/FileDropZone", () => ({
  FileDropZone: ({ children }: { children: ReactNode }) => (
    <div>{children}</div>
  ),
}));
vi.mock("@/lib/auth/hooks/useAuth", () => ({
  useAuth: () => ({
    user: { id: "user-mei", email: "mei.tanaka@acme.com" },
    isUserLoading: false,
    isLoggedIn: true,
  }),
}));
const toast = vi.hoisted(() => vi.fn());
vi.mock("@/components/molecules/Toast/use-toast", () => ({
  toast,
  useToast: () => ({ toast }),
}));

const ACME: UserInvitationResponse = {
  id: "inv-acme",
  org_id: "org-acme",
  org_name: "Acme",
  org_slug: "acme",
  is_admin: false,
  is_billing_manager: false,
  invited_by: "Nicholas",
  expires_at: new Date("2026-12-29T17:00:00Z"),
  created_at: new Date("2026-12-21T12:00:00Z"),
};
const BRIGHTBOOKS: UserInvitationResponse = {
  ...ACME,
  id: "inv-brightbooks",
  org_id: "org-brightbooks",
  org_name: "Brightbooks",
  is_billing_manager: true,
  expires_at: new Date("2026-12-30T17:00:00Z"),
};

const GENERAL: TeamResponse = {
  id: "team-general",
  name: "General",
  slug: "general",
  description: null,
  is_default: true,
  join_policy: "OPEN",
  org_id: ACME.org_id,
  member_count: 13,
  is_member: true,
  created_at: new Date("2026-01-01T00:00:00Z"),
};
const DESIGN = {
  ...GENERAL,
  id: "team-design",
  name: "Design",
  is_default: false,
  member_count: 6,
};
const FINANCE = {
  ...DESIGN,
  id: "team-finance",
  name: "Finance",
  join_policy: "PRIVATE",
  member_count: 3,
};
const OTHERS_TEAM = {
  ...DESIGN,
  id: "team-ops",
  name: "Ops",
  is_member: false,
};

function person(id: string, name: string, isOwner = false): OrgMemberResponse {
  return {
    id: `member-${id}`,
    user_id: `user-${id}`,
    email: `${id}@acme.com`,
    name,
    is_owner: isOwner,
    is_admin: isOwner,
    is_billing_manager: false,
    is_you: false,
    joined_at: new Date("2026-01-01T00:00:00Z"),
  };
}

const MEI = person("mei", "Mei Tanaka");
const NICHOLAS = person("nicholas", "Nicholas", true);
const NADIA = person("nadia", "Nadia Rahman");
const LEE = person("lee", "Lee Chen");

let waiting: UserInvitationResponse[] = [];
let answered: string[] = [];
let listedFor: (string | null)[] = [];
let urlUpdates: URLSearchParams[] = [];

function mockAnswer(
  verb: "accept" | "decline",
  refusal?: string,
  code: InvitationRefusalCode = "no_longer_available",
) {
  server.use(
    http.post(
      `/api/proxy/api/invitations/by-id/:invitationId/${verb}`,
      ({ params }) => {
        const id = String(params.invitationId);
        answered.push(`${verb} ${id}`);
        if (refusal) {
          return HttpResponse.json({ detail: refusal, code }, { status: 409 });
        }
        const invitation = waiting.find((each) => each.id === id);
        waiting = waiting.filter((each) => each.id !== id);
        return verb === "decline"
          ? new HttpResponse(null, { status: 204 })
          : HttpResponse.json({
              orgId: invitation?.org_id,
              message: "Invitation accepted",
            });
      },
    ),
  );
}

function mockCompany(teams: TeamResponse[], members: OrgMemberResponse[]) {
  server.use(
    getGetV2ListWorkspacesMockHandler(({ request }) => {
      listedFor.push(request.headers.get("X-Org-Id"));
      return teams;
    }),
    getGetV2ListOrganizationMembersMockHandler(({ request }) => {
      listedFor.push(request.headers.get("X-Org-Id"));
      return members;
    }),
  );
}

function openHome(href = "/home", queryClient?: QueryClient) {
  return render(
    <NuqsTestingAdapter
      hasMemory
      searchParams={href.split("?")[1] ?? ""}
      onUrlUpdate={({ searchParams }) => urlUpdates.push(searchParams)}
    >
      <CopilotPage />
    </NuqsTestingAdapter>,
    { queryClient },
  );
}

function sheet() {
  return screen.findByRole("dialog");
}

async function openAcme() {
  openHome(getInvitationHref());
  return sheet();
}

function press(container: HTMLElement, name: string | RegExp) {
  return userEvent.click(within(container).getByRole("button", { name }));
}

beforeEach(() => {
  vi.useFakeTimers({
    toFake: ["Date"],
    now: new Date("2026-12-22T17:00:00Z"),
  });
  vi.stubEnv("NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS", "true");
  window.localStorage.clear();
  router.replace.mockClear();
  toast.mockClear();
  waiting = [ACME];
  answered = [];
  listedFor = [];
  urlUpdates = [];
  useOrgTeamStore.setState({
    ...useOrgTeamStore.getInitialState(),
    activeOrgID: "org-mei",
    isLoaded: true,
    isOrgOpen: true,
  });
  server.use(
    getGetV2ListPendingInvitationsForCurrentUserMockHandler(() => waiting),
    getGetV2ListUserOrganizationsMockHandler([]),
    // No team plan waits for them either.
    http.get("/api/proxy/api/orgs/default", () =>
      HttpResponse.json({ id: "org-mei", team_plan_ready: false }),
    ),
  );
});

afterEach(() => {
  usePlanCardStore.setState({ isShown: null });
  vi.useRealTimers();
  vi.unstubAllEnvs();
});

describe("Home's bar for an invitation", () => {
  it.each([
    [{}, "You're invited to join Acme. It stays open until Mon, Dec 28."],
    [
      { is_admin: true },
      "You're invited to join Acme as an admin. It stays open until Mon, Dec 28.",
    ],
    [
      { is_billing_manager: true },
      "You're invited to join Acme as a billing manager. It stays open until Mon, Dec 28.",
    ],
    [
      { is_admin: true, is_billing_manager: true },
      "You're invited to join Acme as an admin and billing manager. It stays open until Mon, Dec 28.",
    ],
  ])("says who invited them and as what: %o", async (role, sentence) => {
    waiting = [{ ...ACME, ...role }];
    openHome();

    expect(await screen.findByText(sentence)).toBeDefined();
    expect(screen.queryByText("Turn on notifications")).toBeNull();
  });

  describe("in a company", () => {
    const BAR = /^You're invited to join Acme/;

    async function openCompany(plan: OrgPlanResponse["state"]) {
      const company = { id: "org-globex", name: "Globex", slug: "globex" };
      useOrgTeamStore.setState({
        activeOrgID: company.id,
        orgs: [
          { ...company, avatarUrl: null, isPersonal: false, memberCount: 3 },
        ],
      });
      server.use(
        http.get("*/api/orgs/org-globex/plan", () =>
          HttpResponse.json({
            org_id: "org-globex",
            state: plan,
            owner_name: "Dana",
            can_renew: false,
          }),
        ),
      );
      const queryClient = new QueryClient({
        defaultOptions: { queries: { retry: false } },
      });
      openHome("/home", queryClient);
      await waitFor(() =>
        expect(
          queryClient.getQueryData(
            getGetV2GetOrganizationPlanQueryKey("org-globex"),
          ),
        ).toBeDefined(),
      );
      // The bar waits for the invitations as well.
      await waitFor(() => expect(queryClient.isFetching()).toBe(0));
    }

    it("shows while its plan runs", async () => {
      await openCompany("active");

      expect(await screen.findByText(BAR)).toBeDefined();
    });

    it("gives way to Home's card about a plan that has ended", async () => {
      await openCompany("ended");
      expect(screen.queryByText(BAR)).toBeNull();

      act(() => usePlanCardStore.setState({ isShown: true }));
      expect(screen.queryByText(BAR)).toBeNull();
    });

    it("shows without a plan once Home knows that it has no card", async () => {
      await openCompany("none");
      expect(screen.queryByText(BAR)).toBeNull();

      act(() => usePlanCardStore.setState({ isShown: false }));
      expect(await screen.findByText(BAR)).toBeDefined();
    });
  });

  it("counts several, and opens them as a list, the first to end first", async () => {
    waiting = [BRIGHTBOOKS, ACME];
    openHome();

    expect(
      await screen.findByText("2 invitations are waiting for you."),
    ).toBeDefined();
    await userEvent.click(
      screen.getByRole("button", { name: "View invitations" }),
    );

    const dialog = await screen.findByRole("dialog", {
      name: "Invitations for you",
    });
    const rows = within(dialog).getAllByRole("listitem");
    expect(rows.map(normalizeWhitespace)).toEqual([
      expect.stringContaining(
        "Acme invited youAs a member · until Mon, Dec 28",
      ),
      expect.stringContaining(
        "Brightbooks invited youAs a billing manager · until Tue, Dec 29",
      ),
    ]);

    await press(dialog, "Join Brightbooks");
    expect(
      await screen.findByRole("dialog", { name: "Join Brightbooks?" }),
    ).toBeDefined();
    expect(answered).toEqual([]);
  });

  it("stays hidden on this device until something new waits", async () => {
    const first = openHome();
    await userEvent.click(
      await screen.findByRole("button", { name: "Hide invitation" }),
    );
    expect(screen.queryByText(/You're invited to join/)).toBeNull();
    expect(screen.getByText("Turn on notifications")).toBeDefined();
    first.unmount();

    const second = openHome();
    expect(await screen.findByText("Turn on notifications")).toBeDefined();
    expect(screen.queryByText(/You're invited to join/)).toBeNull();
    second.unmount();

    waiting = [ACME, BRIGHTBOOKS];
    openHome();
    expect(
      await screen.findByText("2 invitations are waiting for you."),
    ).toBeDefined();
  });

  it("comes back when the hidden invitation is sent again", async () => {
    const first = openHome();
    await userEvent.click(
      await screen.findByRole("button", { name: "Hide invitation" }),
    );
    first.unmount();

    waiting = [{ ...ACME, expires_at: new Date("2027-01-05T17:00:00Z") }];
    openHome();
    expect(
      await screen.findByText(
        "You're invited to join Acme. It stays open until Mon, Jan 4.",
      ),
    ).toBeDefined();
  });

  it("gives way to the usual bar when nothing waits", async () => {
    waiting = [];
    openHome();

    expect(await screen.findByText("Turn on notifications")).toBeDefined();
  });

  it("shows no bar when the invitations can't be read", async () => {
    server.use(
      http.get("/api/proxy/api/invitations/pending", () =>
        HttpResponse.json({ detail: "Down" }, { status: 500 }),
      ),
    );
    vi.useFakeTimers({ shouldAdvanceTime: true });
    openHome();

    // Past the pause before the list is asked for once more.
    await act(() => vi.advanceTimersByTimeAsync(2_000));
    expect(await screen.findByText("Turn on notifications")).toBeDefined();
    expect(screen.queryByText(/invited/)).toBeNull();
  });

  it("asks for nothing with organizations off", async () => {
    vi.stubEnv("NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS", "false");
    let asked = 0;
    server.use(
      getGetV2ListPendingInvitationsForCurrentUserMockHandler(() => {
        asked += 1;
        return waiting;
      }),
    );
    openHome(getInvitationHref());

    expect(await screen.findByText("Turn on notifications")).toBeDefined();
    expect(asked).toBe(0);
    expect(screen.queryByRole("dialog")).toBeNull();
  });
});

describe("the invitation's sheet", () => {
  it.each([
    [
      {},
      "invited you as a member",
      "You'll work there with Otto and the workflows Acme has built. Acme pays for the work you do.",
    ],
    [
      { is_admin: true },
      "invited you as an admin",
      "You'll work there with Otto, and manage Acme's people and teams. Acme pays for the work you do.",
    ],
    [
      { is_billing_manager: true },
      "invited you as a billing manager",
      "You'll work there with Otto, and see Acme's plan and spend. Acme pays for the work you do.",
    ],
    [
      { is_admin: true, is_billing_manager: true },
      "invited you as an admin and billing manager",
      "You'll work there with Otto, and manage Acme's people, teams, plan and spend. Acme pays for the work you do.",
    ],
  ])("says what joining means: %o", async (role, line, sentence) => {
    waiting = [{ ...ACME, ...role }];
    const dialog = await openAcme();

    expect(within(dialog).getByText(line)).toBeDefined();
    expect(
      within(dialog).getByText(
        `${sentence} Your own work stays yours, and you can switch between the two at any time.`,
      ),
    ).toBeDefined();
    expect(within(dialog).getByText("Open until Mon, Dec 28.")).toBeDefined();
  });

  it("asks afresh about another one that arrives while the first is being declined", async () => {
    const dialog = await openAcme();
    await press(dialog, "Decline instead");

    waiting = [ACME, BRIGHTBOOKS];
    act(() => {
      window.dispatchEvent(new Event("visibilitychange"));
    });
    await press(
      await screen.findByRole("dialog", { name: "Invitations for you" }),
      "Join Brightbooks",
    );

    const next = await screen.findByRole("dialog", {
      name: "Join Brightbooks?",
    });
    expect(
      within(next).getByRole("button", { name: "Join Brightbooks" }),
    ).toBeDefined();
    expect(within(next).queryByText(/Decline this invitation/)).toBeNull();
  });

  it("opens the one an address names among several", async () => {
    waiting = [ACME, BRIGHTBOOKS];
    openHome(getInvitationHref(BRIGHTBOOKS.id));

    expect(
      await screen.findByRole("dialog", { name: "Join Brightbooks?" }),
    ).toBeDefined();
  });

  it("opens nothing for an invitation that is gone, and forgets the address", async () => {
    openHome(getInvitationHref("inv-withdrawn"));

    expect(await screen.findByText(/You're invited to join/)).toBeDefined();
    expect(screen.queryByRole("dialog")).toBeNull();
    await waitFor(() =>
      expect(urlUpdates.at(-1)?.has(INVITATION_PARAM)).toBe(false),
    );
  });

  it("leaves the invitation waiting on Not now", async () => {
    const dialog = await openAcme();
    await press(dialog, "Not now");

    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    expect(answered).toEqual([]);
    expect(
      await screen.findByText(/You're invited to join Acme/),
    ).toBeDefined();
  });

  it("asks before it declines, then says so on Home", async () => {
    mockAnswer("decline");
    const dialog = await openAcme();

    await press(dialog, "Decline instead");
    expect(
      within(dialog).getByText(
        "Decline this invitation? To join later you would need a new one.",
      ),
    ).toBeDefined();
    expect(document.activeElement).toBe(within(dialog).getByRole("group"));
    await press(dialog, "Keep it");
    expect(document.activeElement).toBe(
      within(dialog).getByRole("button", { name: "Decline instead" }),
    );
    expect(answered).toEqual([]);

    await press(dialog, "Decline instead");
    await press(dialog, "Decline");
    await waitFor(() => expect(answered).toEqual(["decline inv-acme"]));
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    expect(toast).toHaveBeenCalledWith(
      expect.objectContaining({ title: "Invitation to Acme declined" }),
    );
    expect(await screen.findByText("Turn on notifications")).toBeDefined();
  });

  it.each(["accept", "decline"] as const)(
    "takes an invitation away on %s though the list can't be read again",
    async (answer) => {
      mockAnswer(answer);
      const dialog = await openAcme();
      mockCompany([GENERAL], [NICHOLAS, MEI]);
      server.use(
        http.get("/api/proxy/api/invitations/pending", () =>
          HttpResponse.json({ detail: "Down" }, { status: 500 }),
        ),
      );
      if (answer === "accept") {
        await press(dialog, "Join Acme");
        await within(dialog).findByRole("heading", { name: "You're in Acme" });
        await press(dialog, "Close");
      } else {
        await press(dialog, "Decline instead");
        await press(dialog, "Decline");
      }

      expect(await screen.findByText("Turn on notifications")).toBeDefined();
      expect(screen.queryByText(/You're invited to join/)).toBeNull();
    },
  );

  it("gives the server's reason when joining is refused, and can be tried again", async () => {
    const reason = "Invitation is no longer available";
    mockAnswer("accept", reason);
    const dialog = await openAcme();
    await press(dialog, "Join Acme");

    expect((await within(dialog).findByRole("alert")).textContent).toBe(reason);
    expect(
      within(dialog).getByRole("button", { name: "Not now" }),
    ).toBeDefined();

    mockAnswer("accept");
    mockCompany([GENERAL], [NICHOLAS, MEI]);
    await press(dialog, "Join Acme");
    expect(
      await within(dialog).findByRole("heading", { name: "You're in Acme" }),
    ).toBeDefined();
  });

  it("says who sent it, and who can make room when no seat is free", async () => {
    mockAnswer("accept", "All 5 seats are taken.", "no_free_seat");
    const dialog = await openAcme();
    expect(
      within(dialog).getByText("invited you as a member").parentElement
        ?.textContent,
    ).toMatch(/^Nicholas/);
    await press(dialog, "Join Acme");

    expect((await within(dialog).findByRole("alert")).textContent).toBe(
      "Acme has no free seat right now. Ask Nicholas to make room, then try again.",
    );
  });

  it("gives the server's reason when declining is refused", async () => {
    mockAnswer("decline", "Invitation is no longer available");
    const dialog = await openAcme();
    await press(dialog, "Decline instead");
    await press(dialog, "Decline");

    expect((await within(dialog).findByRole("alert")).textContent).toBe(
      "Invitation is no longer available",
    );
    expect(toast).not.toHaveBeenCalled();
  });

  it("keeps a long name off its buttons", async () => {
    const name = "Northwind Trading and Logistics Holdings";
    waiting = [{ ...ACME, org_name: name }];
    const dialog = await openAcme();

    expect(within(dialog).getByRole("heading").textContent).toBe(
      `Join ${name}?`,
    );
    expect(within(dialog).getByRole("button", { name: "Join" })).toBeDefined();
  });
});

describe("the welcome after joining", () => {
  // What the app's provider does once the organization has loaded: opening it
  // waits for that, and must not outlive the test.
  async function finishOpening() {
    act(() => {
      useOrgTeamStore.getState().arriveAt("/home");
      useOrgTeamStore.getState().setLoaded(true);
    });
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
  }

  async function join() {
    mockAnswer("accept");
    const dialog = await openAcme();
    await press(dialog, "Join Acme");
    await within(dialog).findByRole("heading", { name: "You're in Acme" });
    expect(
      screen.getByRole("dialog", { name: "You're in Acme" }),
    ).toBeDefined();
    return dialog;
  }

  it("shows the person's teams and who is there, and opens the organization", async () => {
    mockCompany(
      [DESIGN, OTHERS_TEAM, FINANCE, GENERAL],
      [NADIA, MEI, LEE, NICHOLAS, person("g", "Grace"), person("s", "Sam")],
    );
    const dialog = await join();

    expect(answered).toEqual(["accept inv-acme"]);
    expect(
      within(dialog).getByText("Nicholas invited you. You're a member."),
    ).toBeDefined();
    const rows = await within(dialog).findAllByRole("listitem");
    expect(rows.map((row) => row.textContent)).toEqual([
      expect.stringContaining("GeneralEveryone at Acme · 13 members"),
      expect.stringContaining("Design6 members"),
      expect.stringContaining("FinancePrivate · 3 members"),
    ]);
    expect(
      within(dialog).getByText("Nicholas, Nadia, Lee and 2 others"),
    ).toBeDefined();
    expect(new Set(listedFor)).toEqual(new Set([ACME.org_id]));
    expect(useOrgTeamStore.getState().activeOrgID).toBe("org-mei");

    await press(dialog, "Open Acme");
    await waitFor(() => expect(router.replace).toHaveBeenCalledWith("/home"));
    expect(useOrgTeamStore.getState().activeOrgID).toBe(ACME.org_id);
    await finishOpening();
  });

  it("opens the first team that isn't General", async () => {
    mockCompany([GENERAL, DESIGN], [NICHOLAS, MEI]);
    const dialog = await join();

    expect(
      await within(dialog).findByText("Just you and Nicholas so far"),
    ).toBeDefined();
    await press(dialog, "See Design");
    await waitFor(() =>
      expect(router.replace).toHaveBeenCalledWith("/teams/team-design"),
    );
    expect(router.replace).not.toHaveBeenCalledWith("/home");
    expect(useOrgTeamStore.getState().activeOrgID).toBe(ACME.org_id);
    await finishOpening();
  });

  it("lists four teams and counts the rest", async () => {
    const teams = [2, 3, 4, 5, 6].map((n) => ({
      ...DESIGN,
      id: `team-${n}`,
      name: `Team ${n}`,
      member_count: 1,
    }));
    mockCompany([GENERAL, ...teams], [NICHOLAS, NADIA, MEI]);
    const dialog = await join();

    expect(await within(dialog).findByText("and 2 more")).toBeDefined();
    expect(within(dialog).getAllByText("1 member")).toHaveLength(3);
    expect(within(dialog).getByText("Nicholas and Nadia")).toBeDefined();
  });

  it("keeps the heading and the way in when the lists can't be read", async () => {
    server.use(
      getGetV2ListWorkspacesMockHandler401(),
      getGetV2ListOrganizationMembersMockHandler401(),
    );
    vi.useFakeTimers({ shouldAdvanceTime: true });
    const dialog = await join();

    // Past the pause before each list is asked for once more.
    await act(() => vi.advanceTimersByTimeAsync(2_000));
    await waitFor(() =>
      expect(within(dialog).queryByText("Your teams")).toBeNull(),
    );
    expect(within(dialog).queryByText("Who's here")).toBeNull();
    expect(
      within(dialog).getByRole("button", { name: "Open Acme" }),
    ).toBeDefined();
  });

  it("closes to the person's own Home, where the next invitation waits", async () => {
    waiting = [ACME, BRIGHTBOOKS];
    mockAnswer("accept");
    mockCompany([GENERAL], [NICHOLAS, MEI]);
    openHome(getInvitationHref(ACME.id));
    const dialog = await sheet();
    await press(dialog, "Join Acme");
    await within(dialog).findByRole("heading", { name: "You're in Acme" });
    await press(dialog, "Close");

    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    expect(
      await screen.findByText(/You're invited to join Brightbooks/),
    ).toBeDefined();
    expect(useOrgTeamStore.getState().activeOrgID).toBe("org-mei");
  });
});
