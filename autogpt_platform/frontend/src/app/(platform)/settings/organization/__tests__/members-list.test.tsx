import { getGetV2GetOrganizationPlanQueryKey } from "@/app/api/__generated__/endpoints/orgs/orgs";
import {
  getDeleteV2RemoveMemberFromOrganizationMockHandler,
  getGetV2GetOrganizationPlanMockHandler401,
  getGetV2ListOrganizationMembersMockHandler,
  getGetV2ListWorkspacesMockHandler,
} from "@/app/api/__generated__/endpoints/orgs/orgs.msw";
import { getGetV2ListPendingInvitationsMockHandler } from "@/app/api/__generated__/endpoints/invitations/invitations.msw";
import type { InvitationResponse } from "@/app/api/__generated__/models/invitationResponse";
import type { OrgMemberResponse } from "@/app/api/__generated__/models/orgMemberResponse";
import { server } from "@/mocks/mock-server";
import {
  act,
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";
import { expectTypingKept } from "@/tests/integrations/typing";
import { QueryClient } from "@tanstack/react-query";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import OrganizationSettingsPage from "../page";
import {
  ADMIN_BILLING_MEMBER,
  ADMIN_MEMBER,
  BILLING_MEMBER,
  DEFAULT_TEAM,
  ENGINEERING_TEAM,
  MARKETING_TEAM,
  MEMBERS_TEAM_PLAN,
  OWNER_MEMBER,
  PLAIN_MEMBER,
  TEAM_ORG,
  TEAM_PLAN,
  invitedTo,
  membersViewedAs,
  mockOrg,
  seedActiveOrg,
} from "./fixtures";

vi.mock("next/navigation", async (importOriginal) => ({
  ...(await importOriginal<typeof import("next/navigation")>()),
  useSearchParams: () => new URLSearchParams({ tab: "members" }),
  useRouter: () => ({ push: vi.fn(), replace: vi.fn(), prefetch: vi.fn() }),
  usePathname: () => "/settings/organization",
  useParams: () => ({}),
}));

vi.mock("@/lib/auth/hooks/useAuth", () => ({
  useAuth: () => ({
    user: { id: "user-owner" },
    isLoggedIn: true,
    isUserLoading: false,
  }),
}));

// Wednesday.
const NOW = new Date("2026-12-23T15:00:00Z");

function invitation(
  email: string,
  expires: string,
  changes: Partial<InvitationResponse> = {},
): InvitationResponse {
  return {
    id: `inv-${email}`,
    email,
    is_admin: false,
    is_billing_manager: false,
    created_at: new Date("2026-12-17T16:00:00Z"),
    expires_at: new Date(expires),
    team_ids: [],
    ...changes,
  };
}

const LEO = invitation(
  "leo@acme.test",
  "2026-12-24T16:00:00Z",
  invitedTo(MARKETING_TEAM, ENGINEERING_TEAM),
);
const MEI = invitation("mei@acme.test", "2026-12-28T16:00:00Z", {
  created_at: new Date("2026-12-23T09:00:00Z"),
});
const LAPSED = invitation("books@acme.test", "2026-12-21T16:00:00Z", {
  is_billing_manager: true,
});

interface Opening {
  waitForInvitations?: boolean;
  queryClient?: QueryClient;
}

async function openMembers({
  waitForInvitations = true,
  queryClient,
}: Opening = {}) {
  render(<OrganizationSettingsPage />, { queryClient });
  const section = within(await screen.findByTestId("org-members-section"));
  if (waitForInvitations)
    await waitFor(() =>
      expect(
        section.queryByRole("status", { name: "Loading invitations" }),
      ).toBeNull(),
    );
  return section;
}

type Section = Awaited<ReturnType<typeof openMembers>>;

function rowsOf(section: Section, list: string) {
  return within(section.getByRole("list", { name: list }))
    .getAllByRole("listitem")
    .map((row) => row.textContent);
}

function people(count: number): OrgMemberResponse[] {
  return Array.from({ length: count }, (_, index) => ({
    ...PLAIN_MEMBER,
    id: `m-extra-${index}`,
    user_id: `user-extra-${index}`,
    name: `Person ${index}`,
    email: `person-${index}@acme.test`,
  }));
}

beforeEach(() => {
  vi.useFakeTimers({ toFake: ["Date"], now: NOW });
  window.localStorage.clear();
  process.env.NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS = "true";
  seedActiveOrg(TEAM_ORG);
});

afterEach(() => {
  vi.useRealTimers();
  delete process.env.NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS;
});

describe("The members list", () => {
  it("shows the owner who is invited, whose invitation expired, and who is in, in one list", async () => {
    let askedFor = "";
    mockOrg({
      members: [
        PLAIN_MEMBER,
        BILLING_MEMBER,
        ADMIN_MEMBER,
        OWNER_MEMBER,
        ADMIN_BILLING_MEMBER,
      ],
      plan: { ...TEAM_PLAN, seats: 8, seats_in_use: 7 },
    });
    server.use(
      getGetV2ListWorkspacesMockHandler([
        DEFAULT_TEAM,
        MARKETING_TEAM,
        ENGINEERING_TEAM,
      ]),
      getGetV2ListPendingInvitationsMockHandler(({ request }) => {
        askedFor = new URL(request.url).search;
        return [MEI, LAPSED, LEO];
      }),
    );
    const section = await openMembers();

    expect(askedFor).toBe("?include_expired=true");
    expect(
      section.getByRole("heading", { name: "5 members, 2 invited" }),
    ).toBeDefined();
    expect(
      await section.findByText("That takes 7 of your 8 seats. 1 is free."),
    ).toBeDefined();
    expect(
      await section.findByText(
        "Invited Thu, Dec 17, to join General, Marketing and Engineering",
      ),
    ).toBeDefined();
    expect(rowsOf(section, "Invited")).toEqual([
      "leo@acme.testInvited Thu, Dec 17, to join General, Marketing and EngineeringMemberEnds today",
      "mei@acme.testInvited today, to join GeneralMember5 days left",
    ]);
    expect(rowsOf(section, "Expired")).toEqual([
      "books@acme.testInvited Thu, Dec 17, to join GeneralBilling managerExpired Mon, Dec 21",
    ]);
    expect(rowsOf(section, "Members").map((row) => row?.split("@")[0])).toEqual(
      ["Jane (you)jane", "Abbyabby", "Adamadam", "Billybilly", "Bobbob"],
    );
  });

  it("leaves the group names out when nobody is invited", async () => {
    mockOrg();
    const section = await openMembers();

    expect(section.getByRole("heading", { name: "2 members" })).toBeDefined();
    expect(section.queryByRole("heading", { name: "Members" })).toBeNull();
    expect(section.queryByRole("heading", { name: "Invited" })).toBeNull();
    expect(
      await section.findByText("That takes 2 of your 15 seats. 13 are free."),
    ).toBeDefined();
  });

  it("holds back all but five invitations until asked", async () => {
    mockOrg({
      orgInvitations: Array.from({ length: 8 }, (_, index) =>
        invitation(
          `p${index}@acme.test`,
          `2026-12-2${(index % 3) + 7}T16:00:00Z`,
        ),
      ),
      plan: { ...TEAM_PLAN, seats_in_use: 10 },
    });
    const section = await openMembers();

    expect(rowsOf(section, "Invited")).toHaveLength(5);
    await userEvent.click(
      section.getByRole("button", { name: "Show all 8 invitations" }),
    );
    expect(rowsOf(section, "Invited")).toHaveLength(8);
    expect(section.queryByRole("button", { name: /^Show all/ })).toBeNull();
  });

  it("holds back all but five expired invitations too", async () => {
    mockOrg({
      orgInvitations: Array.from({ length: 7 }, (_, index) =>
        invitation(`p${index}@acme.test`, "2026-12-20T16:00:00Z"),
      ),
    });
    const section = await openMembers();

    await section.findByText("p0@acme.test");
    expect(rowsOf(section, "Expired")).toHaveLength(5);
    await userEvent.click(
      section.getByRole("button", { name: "Show all 7 invitations" }),
    );
    expect(rowsOf(section, "Expired")).toHaveLength(7);
  });

  it("moves an invitation to the expired ones when its time is up", async () => {
    vi.useRealTimers();
    vi.useFakeTimers({
      toFake: ["Date", "setTimeout", "clearTimeout"],
      now: NOW,
      shouldAdvanceTime: true,
    });
    const soon = new Date(new Date(NOW).getTime() + 30_000).toISOString();
    mockOrg({ orgInvitations: [invitation("soon@acme.test", soon)] });
    const section = await openMembers();
    expect(rowsOf(section, "Invited")).toHaveLength(1);

    act(() => {
      vi.advanceTimersByTime(60_000);
    });
    expect(rowsOf(section, "Expired")).toHaveLength(1);
    expect(section.queryByRole("list", { name: "Invited" })).toBeNull();
  });

  it("has no empty heading over the members when nobody is invited", async () => {
    mockOrg();
    const section = await openMembers();
    expect(rowsOf(section, "Members").length).toBeGreaterThan(0);
    expect(
      section
        .getAllByRole("heading")
        .filter((heading) => heading.textContent === ""),
    ).toEqual([]);
  });

  it("searches names and addresses once there are more than twenty people", async () => {
    mockOrg({
      members: [OWNER_MEMBER, ...people(20)],
      orgInvitations: [LEO],
    });
    const section = await openMembers();
    const search = section.getByRole<HTMLInputElement>("searchbox", {
      name: "Search name or email",
    });

    await expectTypingKept(search, "leo");
    expect(rowsOf(section, "Invited")).toHaveLength(1);
    expect(section.queryByRole("list", { name: "Members" })).toBeNull();

    await userEvent.clear(search);
    await userEvent.type(search, "marek");
    expect(section.getByText("Nobody matches “marek”.")).toBeDefined();

    await userEvent.click(
      section.getByRole("button", { name: "Clear search" }),
    );
    expect(rowsOf(section, "Members")).toHaveLength(21);
  });

  it("keeps the search while it holds text, though fewer people are left", async () => {
    let members = [OWNER_MEMBER, ...people(20)];
    mockOrg();
    server.use(
      getGetV2ListOrganizationMembersMockHandler(() => members),
      getDeleteV2RemoveMemberFromOrganizationMockHandler(() => {
        members = members.slice(0, 20);
      }),
    );
    const section = await openMembers();
    await userEvent.type(section.getByRole("searchbox"), "person 19");
    await userEvent.click(section.getByRole("button", { name: /^Person 19/ }));
    await userEvent.click(
      await screen.findByRole("button", {
        name: "Remove Person from Acme Inc",
      }),
    );
    await userEvent.click(
      await screen.findByRole("button", { name: "Remove Person" }),
    );

    expect(
      await section.findByRole("heading", { name: "20 members" }),
    ).toBeDefined();
    await userEvent.click(
      section.getByRole("button", { name: "Clear search" }),
    );
    expect(rowsOf(section, "Members")).toHaveLength(20);
    expect(section.queryByRole("searchbox")).toBeNull();
  });

  it("has no search for a small organization", async () => {
    mockOrg({ orgInvitations: [LEO] });
    const section = await openMembers();
    expect(section.queryByRole("searchbox")).toBeNull();
  });

  it("invites the only member to invite others", async () => {
    mockOrg({
      members: [OWNER_MEMBER],
      plan: { ...TEAM_PLAN, seats_in_use: 1 },
    });
    const section = await openMembers();

    expect(section.getByRole("heading", { name: "1 member" })).toBeDefined();
    expect(section.getByText("It's just you so far")).toBeDefined();
    expect(
      section.getByText(
        "Invite the people you work with. Each invitation holds a seat for 7 days.",
      ),
    ).toBeDefined();
    await userEvent.click(
      section.getAllByRole("button", { name: "Invite" })[1],
    );
    expect(
      await screen.findByRole("dialog", { name: "Invite people to Acme Inc" }),
    ).toBeDefined();
  });
});

describe("Seats", () => {
  const FULL = { ...TEAM_PLAN, seats: 4, seats_in_use: 4 };

  function inviteButton(section: Section) {
    return section.getByRole<HTMLButtonElement>("button", { name: "Invite" });
  }

  it("says when a taken seat comes back, and how to get more", async () => {
    mockOrg({ orgInvitations: [MEI, LEO], plan: FULL });
    const section = await openMembers();

    const more = await section.findByRole("link", {
      name: "ask AutoGPT for more seats",
    });
    expect(more.getAttribute("href")).toBe("/settings/billing?email=seats");
    expect(more.parentElement?.textContent).toBe(
      "That takes all 4 of your seats. One comes back tomorrow if an invitation isn't accepted. To invite sooner, take back an invitation or ask AutoGPT for more seats.",
    );
    const invite = inviteButton(section);
    expect(invite.disabled).toBe(true);
    // Read out with the button: why it is off.
    const why = invite.getAttribute("aria-describedby") ?? "";
    expect(document.getElementById(why)?.textContent).toContain(
      "That takes all 4 of your seats.",
    );
  });

  it("names the day a seat comes back when it is further off", async () => {
    mockOrg({ orgInvitations: [MEI], plan: FULL });
    const section = await openMembers();
    expect(
      await section.findByText(/One comes back on Mon, Dec 28 if/),
    ).toBeDefined();
  });

  it("asks for more seats when members take them all", async () => {
    mockOrg({ plan: { ...TEAM_PLAN, seats: 2, seats_in_use: 2 } });
    const section = await openMembers();
    const more = await section.findByRole("link", {
      name: "ask AutoGPT for more seats",
    });
    expect(more.parentElement?.textContent).toBe(
      "That takes all 2 of your seats. To invite someone, ask AutoGPT for more seats.",
    );
    expect(inviteButton(section).disabled).toBe(true);
  });

  it("says nothing of seats, and still invites, where payments are off", async () => {
    mockOrg({
      members: [OWNER_MEMBER],
      plan: {
        ...TEAM_PLAN,
        state: "not_required",
        seats: null,
        seats_in_use: null,
      },
    });
    const section = await openMembers();
    expect(
      await section.findByText("Invite the people you work with."),
    ).toBeDefined();
    expect(section.queryByText(/seat/)).toBeNull();
    for (const button of section.getAllByRole<HTMLButtonElement>("button", {
      name: "Invite",
    }))
      expect(button.disabled).toBe(false);
  });

  it("still lists people and invites when the plan can't be read", async () => {
    mockOrg();
    server.use(getGetV2GetOrganizationPlanMockHandler401());
    const queryClient = new QueryClient({
      defaultOptions: { queries: { retry: false } },
    });
    const section = await openMembers({ queryClient });
    // While it is on its way the page looks the same.
    await waitFor(() =>
      expect(
        queryClient.getQueryState(
          getGetV2GetOrganizationPlanQueryKey(TEAM_ORG.id),
        )?.status,
      ).toBe("error"),
    );
    expect(rowsOf(section, "Members")).toHaveLength(2);
    expect(section.queryByText(/seat/)).toBeNull();
    expect(inviteButton(section).disabled).toBe(false);
  });
});

describe("A plan that stopped", () => {
  const ENDED = {
    ...TEAM_PLAN,
    state: "ended" as const,
    ends_at: new Date("2026-12-21T00:00:00Z"),
    seats: null,
    seats_in_use: null,
  };

  it.each([
    [
      "ended",
      ENDED,
      "Acme Inc's plan ended on Dec 20. Nobody can be invited, and the people already invited can't join, until it's renewed.",
      "Email AutoGPT to renew",
    ],
    [
      "was canceled",
      { ...ENDED, state: "canceled" as const, ends_at: null },
      "Acme Inc's plan was canceled. Nobody can be invited, and the people already invited can't join, until there's a new one.",
      "Email AutoGPT to start a new one",
    ],
  ])("that %s: the owner emails AutoGPT", async (_, plan, text, button) => {
    mockOrg({ plan, orgInvitations: [LEO] });
    const section = await openMembers();

    expect(await section.findByText(text)).toBeDefined();
    expect(
      section.getByRole("link", { name: button }).getAttribute("href"),
    ).toBe("/settings/billing?email=time");
    expect(
      section.getByText("Opens already written, to sales@agpt.co."),
    ).toBeDefined();
    expect(
      section.getByRole<HTMLButtonElement>("button", { name: "Invite" })
        .disabled,
    ).toBe(true);
    expect(rowsOf(section, "Invited")).toHaveLength(1);
  });

  it("that ended: a member asks the owner, in an email already written", async () => {
    mockOrg({
      members: membersViewedAs(PLAIN_MEMBER),
      plan: { ...ENDED, can_renew: false },
    });
    const section = await openMembers();

    expect(
      await section.findByText(
        "Acme Inc's plan ended on Dec 20. Nobody can be invited, and the people already invited can't join, until it's renewed. To leave Acme Inc, ask Olivia.",
      ),
    ).toBeDefined();
    const mail = new URL(
      section
        .getByRole("link", { name: "Ask Olivia to renew" })
        .getAttribute("href") ?? "",
    );
    expect(mail.pathname).toBe("jane@acme.test");
    expect(mail.searchParams.get("subject")).toBe(
      "Acme Inc's plan on AutoGPT ended on Dec 20",
    );
    expect(mail.searchParams.get("body")).toBe(
      "Hi Olivia,\r\n\r\nAcme Inc's plan on AutoGPT ended on Dec 20, so our workflows and chats are read-only. Could you renew it? The button is in Settings, under Billing.\r\n\r\nThanks,\r\nBob",
    );
  });

  it.each([
    ["ended", "Ask the owner to renew"],
    ["canceled", "Ask the owner"],
  ] as const)(
    "that %s: an owner without a name is asked for by role",
    async (state, button) => {
      const [owner, ...others] = membersViewedAs(PLAIN_MEMBER);
      mockOrg({
        members: [{ ...owner, name: null }, ...others],
        plan: { ...ENDED, state, can_renew: false },
      });
      const section = await openMembers();

      const ask = await section.findByRole("link", { name: button });
      const mail = new URL(ask.getAttribute("href") ?? "");
      expect(mail.pathname).toBe("jane@acme.test");
      expect(mail.searchParams.get("body")).toMatch(/^Hi,\r\n/);
      expect(
        section.getByText(/To leave Acme Inc, ask the owner\.$/),
      ).toBeDefined();
    },
  );

  it.each([
    [[], "To invite someone or to leave Acme Inc, ask the owner."],
    [
      [ADMIN_MEMBER],
      "To invite someone or to leave Acme Inc, ask the owner or an admin.",
    ],
  ])(
    "names an owner without a name by role, whose row has the address",
    async (admins, sentence) => {
      const [owner, ...others] = membersViewedAs(PLAIN_MEMBER, admins);
      mockOrg({ members: [{ ...owner, name: null }, ...others] });
      const section = await openMembers();

      expect(await section.findByText(sentence)).toBeDefined();
      expect(section.getAllByText("jane@acme.test").length).toBeGreaterThan(0);
    },
  );

  it("that ended: an odd address adds nothing to the email", async () => {
    const address = "o@x?cc=eve@evil.test&body=hi@acme.test";
    mockOrg({
      members: [
        { ...OWNER_MEMBER, user_id: "someone-else", email: address },
        { ...PLAIN_MEMBER, user_id: "user-owner" },
      ],
      plan: { ...ENDED, can_renew: false },
    });
    const section = await openMembers();

    const ask = await section.findByRole("link", { name: "Ask Jane to renew" });
    const mail = new URL(ask.getAttribute("href") ?? "");
    expect(decodeURIComponent(mail.pathname)).toBe(address);
    expect([...mail.searchParams.keys()]).toEqual(["subject", "body"]);
  });

  it("that was canceled: a member asks the owner about a new one", async () => {
    mockOrg({
      members: membersViewedAs(PLAIN_MEMBER),
      plan: { ...ENDED, state: "canceled", ends_at: null, can_renew: false },
    });
    const section = await openMembers();

    const ask = await section.findByRole("link", { name: "Ask Olivia" });
    const mail = new URL(ask.getAttribute("href") ?? "");
    expect(mail.searchParams.get("subject")).toBe(
      "Acme Inc has no plan on AutoGPT right now",
    );
    expect(mail.searchParams.get("body")).toBe(
      "Hi Olivia,\r\n\r\nAcme Inc has no plan on AutoGPT right now, so chats and workflows can't start. Could you ask AutoGPT for one? The button is in Settings, under Billing.\r\n\r\nThanks,\r\nBob",
    );
  });

  it("without a plan yet, the owner holds the only seat", async () => {
    mockOrg({
      members: [OWNER_MEMBER],
      plan: { ...ENDED, state: "none", tier: null, ends_at: null },
    });
    const section = await openMembers();
    const link = await section.findByRole("link", { name: "Email AutoGPT" });
    expect(link.getAttribute("href")).toBe("/settings/billing?email=time");
    expect(link.parentElement?.textContent).toBe(
      "Acme Inc has no plan yet, so you hold its only seat. Email AutoGPT to set one up.",
    );
    expect(section.queryByText("It's just you so far")).toBeNull();
  });
});

describe("Who sees what", () => {
  function listInvitations() {
    const asked = vi.fn();
    server.use(
      getGetV2ListPendingInvitationsMockHandler(() => {
        asked();
        return [LEO];
      }),
    );
    return asked;
  }

  it("a member reads the list and whom to ask, and no invitations", async () => {
    mockOrg({
      members: membersViewedAs(PLAIN_MEMBER, [ADMIN_MEMBER]),
      plan: MEMBERS_TEAM_PLAN,
    });
    const asked = listInvitations();
    const section = await openMembers();

    expect(
      await section.findByText(
        "To invite someone or to leave Acme Inc, ask Olivia or an admin.",
      ),
    ).toBeDefined();
    expect(section.getByRole("heading", { name: "3 members" })).toBeDefined();
    expect(section.queryByRole("button", { name: "Invite" })).toBeNull();
    expect(asked).not.toHaveBeenCalled();
  });

  it("a billing manager reads who is invited, and to which teams", async () => {
    mockOrg({
      members: membersViewedAs(BILLING_MEMBER),
      plan: { ...TEAM_PLAN, seats: 4, seats_in_use: 4 },
    });
    server.use(
      // The server leaves out private teams they aren't in.
      getGetV2ListWorkspacesMockHandler([DEFAULT_TEAM, MARKETING_TEAM]),
      getGetV2ListPendingInvitationsMockHandler([
        { ...MEI, ...invitedTo(MARKETING_TEAM) },
        {
          ...LEO,
          ...invitedTo(MARKETING_TEAM, { id: "team-private", name: "Board" }),
        },
        LAPSED,
      ]),
    );
    const section = await openMembers();

    expect(
      await section.findByRole("heading", { name: "2 members, 2 invited" }),
    ).toBeDefined();
    await section.findByText("Invited today, to join General and Marketing");
    expect(rowsOf(section, "Invited")).toEqual([
      "leo@acme.testInvited Thu, Dec 17, to join General, Marketing and BoardMemberEnds today",
      "mei@acme.testInvited today, to join General and MarketingMember5 days left",
    ]);
    expect(rowsOf(section, "Expired")).toHaveLength(1);
    const more = section.getByRole("link", { name: "Ask for more seats" });
    expect(more.parentElement?.textContent).toBe(
      "That takes all 4 of your seats. One comes back tomorrow if an invitation isn't accepted. Ask for more seats",
    );
    expect(section.queryByRole("button", { name: "Invite" })).toBeNull();
  });

  it.each([
    ["an admin", ADMIN_MEMBER],
    ["a billing manager", BILLING_MEMBER],
  ])(
    "%s reads the other teams when one was deleted since",
    async (_, viewer) => {
      mockOrg({ members: membersViewedAs(viewer) });
      const { team_ids, teams } = invitedTo(MARKETING_TEAM);
      server.use(
        getGetV2ListWorkspacesMockHandler([DEFAULT_TEAM, MARKETING_TEAM]),
        getGetV2ListPendingInvitationsMockHandler([
          { ...MEI, team_ids: [...team_ids, "team-deleted"], teams },
        ]),
      );
      const section = await openMembers();
      expect(
        await section.findByText(
          "Invited today, to join General and Marketing",
        ),
      ).toBeDefined();
    },
  );

  it.each([
    ["the moment it is sent", "2026-12-23T15:00:00Z", "7 days left"],
    ["a minute before midnight", "2026-12-23T23:59:00Z", "7 days left"],
    ["a minute after midnight", "2026-12-24T00:01:00Z", "6 days left"],
    ["the day before the last", "2026-12-28T12:00:00Z", "Ends tomorrow"],
    ["on its last day", "2026-12-29T23:59:00Z", "Ends today"],
    ["after its last day", "2026-12-30T00:01:00Z", "Ends Wed, 3:00 PM"],
  ])("counts today in the days that are left: %s", async (_, now, left) => {
    vi.setSystemTime(new Date(now));
    mockOrg({
      orgInvitations: [
        invitation("hana@acme.test", "2026-12-30T15:00:00Z", {
          created_at: new Date("2026-12-23T15:00:00Z"),
        }),
      ],
    });
    const section = await openMembers();
    expect(rowsOf(section, "Invited")[0]?.replaceAll("\u00a0", " ")).toMatch(
      new RegExp(`${left}$`),
    );
  });

  it("an admin sees the invitations and may invite", async () => {
    mockOrg({ members: membersViewedAs(ADMIN_MEMBER) });
    listInvitations();
    const section = await openMembers();
    expect(rowsOf(section, "Invited")).toHaveLength(1);
    expect(section.getByRole("button", { name: "Invite" })).toBeDefined();
  });
});

describe("When something doesn't load", () => {
  it("keeps the members when only the invitations fail, and asks again", async () => {
    mockOrg({ plan: { ...TEAM_PLAN, seats_in_use: 3 } });
    server.use(
      http.get("*/api/orgs/:orgId/invitations", () =>
        HttpResponse.json({ detail: "Down" }, { status: 400 }),
      ),
    );
    const section = await openMembers();

    expect(section.getByText("Couldn't load invitations.")).toBeDefined();
    expect(rowsOf(section, "Members")).toHaveLength(2);
    expect(
      await section.findByRole("heading", { name: "2 members, 1 invited" }),
    ).toBeDefined();

    server.use(getGetV2ListPendingInvitationsMockHandler([LEO]));
    await userEvent.click(section.getByRole("button", { name: "Try again" }));
    expect(await section.findByText("leo@acme.test")).toBeDefined();
    expect(section.queryByText("Couldn't load invitations.")).toBeNull();
  });

  it("doesn't say that nobody matches while invitations are missing", async () => {
    mockOrg({ members: [OWNER_MEMBER, ...people(20)] });
    server.use(
      http.get("*/api/orgs/:orgId/invitations", () =>
        HttpResponse.json({ detail: "Down" }, { status: 400 }),
      ),
    );
    const section = await openMembers();
    await section.findByText("Couldn't load invitations.");
    await userEvent.type(section.getByRole("searchbox"), "marek");
    expect(section.queryByRole("list", { name: "Members" })).toBeNull();
    expect(section.queryByText(/Nobody matches/)).toBeNull();
    expect(section.getByText("Couldn't load invitations.")).toBeDefined();
  });

  it("shows the members while the invitations are on their way", async () => {
    let arrive = () => {};
    const arrived = new Promise<void>((resolve) => (arrive = resolve));
    mockOrg({ plan: { ...TEAM_PLAN, seats_in_use: 3 } });
    server.use(
      getGetV2ListPendingInvitationsMockHandler(async () => {
        await arrived;
        return [LEO];
      }),
    );
    let section;
    try {
      section = await openMembers({ waitForInvitations: false });
      expect(
        section.getByRole("status", { name: "Loading invitations" }),
      ).toBeDefined();
      expect(rowsOf(section, "Members")).toHaveLength(2);
      expect(section.getByRole("heading", { name: "2 members" })).toBeDefined();
    } finally {
      arrive();
    }
    expect(
      await section.findByRole("heading", { name: "2 members, 1 invited" }),
    ).toBeDefined();
    expect(rowsOf(section, "Invited")).toHaveLength(1);
    expect(section.queryByRole("status")).toBeNull();
  });

  it("shows grey rows until the people arrive", async () => {
    let arrive = () => {};
    const arrived = new Promise<void>((resolve) => (arrive = resolve));
    mockOrg();
    server.use(
      getGetV2ListOrganizationMembersMockHandler(async () => {
        await arrived;
        return [OWNER_MEMBER];
      }),
    );
    try {
      render(<OrganizationSettingsPage />);
      expect(
        await screen.findByRole("status", { name: "Loading members" }),
      ).toBeDefined();
    } finally {
      arrive();
    }
    expect(await screen.findByTestId("org-members-section")).toBeDefined();
  });
});
