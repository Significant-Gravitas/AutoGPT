import { QueryClient } from "@tanstack/react-query";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { makeDashboard } from "@/app/(platform)/home/__tests__/heldItems";
import {
  getGetV2ListPendingInvitationsForCurrentUserMockHandler,
  getGetV2ListPendingInvitationsMockHandler,
} from "@/app/api/__generated__/endpoints/invitations/invitations.msw";
import {
  getGetV2GetOrganizationDetailsMockHandler,
  getGetV2GetOrganizationPlanMockHandler,
  getGetV2ListOrganizationMembersMockHandler,
} from "@/app/api/__generated__/endpoints/orgs/orgs.msw";
import type { InvitationResponse } from "@/app/api/__generated__/models/invitationResponse";
import type { OrgMemberResponse } from "@/app/api/__generated__/models/orgMemberResponse";
import type { OrgPlanResponse } from "@/app/api/__generated__/models/orgPlanResponse";
import { server } from "@/mocks/mock-server";
import { useOrgTeamStore } from "@/services/org-team/store";
import {
  normalizeWhitespace,
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";
import { expectTypingKept } from "@/tests/integrations/typing";

import { EmptySession } from "../../EmptySession/EmptySession";

const me = vi.hoisted(() => ({ id: "user-nora" }));
vi.mock("@/lib/auth/hooks/useAuth", () => ({
  useAuth: () => ({
    user: {
      id: me.id,
      email: "nora@acme.com",
      user_metadata: { name: "Nora Owner" },
    },
    isUserLoading: false,
    isLoggedIn: true,
  }),
}));
const viewport = vi.hoisted(() => ({ isPhone: false }));
vi.mock("../../../useIsMobile", () => ({
  useIsMobile: () => viewport.isPhone,
}));
const toast = vi.hoisted(() => vi.fn());
vi.mock("@/components/molecules/Toast/use-toast", () => ({
  toast,
  useToast: () => ({ toast }),
}));

const NOW = new Date("2026-12-22T17:00:00Z");
const ORG = "org-acme";

const PLAN: OrgPlanResponse = {
  org_id: ORG,
  state: "active",
  tier: "BUSINESS",
  ends_at: new Date("2027-07-01T00:00:00Z"),
  full_access_until: null,
  seats: 15,
  owner_name: "Nora Owner",
  can_renew: true,
  seats_in_use: 1,
};

function person(
  id: string,
  name: string,
  more: Partial<OrgMemberResponse> = {},
): OrgMemberResponse {
  return {
    id: `m-${id}`,
    user_id: `user-${id}`,
    email: `${id}@acme.com`,
    name,
    is_owner: false,
    is_admin: false,
    is_billing_manager: false,
    joined_at: new Date("2026-12-20T00:00:00Z"),
    ...more,
  };
}

const NORA = person("nora", "Nora Owner", { is_owner: true, is_admin: true });
const ADA = person("ada", "Ada Admin", { is_admin: true });
const BILL = person("bill", "Bill", { is_billing_manager: true });
const MO = person("mo", "Mo");

function invitation(
  email: string,
  more: Partial<InvitationResponse> = {},
): InvitationResponse {
  return {
    id: `inv-${email}`,
    email,
    is_admin: false,
    is_billing_manager: false,
    expires_at: new Date("2026-12-28T17:00:00Z"),
    created_at: new Date("2026-12-21T17:00:00Z"),
    team_ids: [],
    ...more,
  };
}

let plan: OrgPlanResponse;
let members: OrgMemberResponse[];
let invitations: InvitationResponse[];
let createdAt: string;
let sent: unknown[];
let listed: number;
let datesRead: number;
let client: QueryClient;

function mockSending(more: Record<string, unknown> = {}) {
  function answer(email: string, id = `inv-${email}`) {
    const made = invitation(email, { id });
    invitations = [...invitations.filter((each) => each.email !== email), made];
    plan = { ...plan, seats_in_use: (plan.seats_in_use ?? 0) + 1 };
    return HttpResponse.json({
      ...made,
      token: "tok-1",
      email_sent: true,
      join_url: "https://platform.example.com/org/invite/tok-1",
      ...more,
    });
  }
  server.use(
    http.post(
      "/api/proxy/api/orgs/:orgId/invitations",
      async ({ request, params }) => {
        const body = (await request.json()) as { email: string };
        sent.push({ create: body, org: params.orgId });
        return answer(body.email);
      },
    ),
    http.post(
      "/api/proxy/api/orgs/:orgId/invitations/:id/resend",
      ({ params }) => {
        sent.push({ resend: params.id });
        const email = String(params.id).replace("inv-", "");
        return answer(email);
      },
    ),
  );
}

function openHome() {
  client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(
    <EmptySession
      createTeamId={null}
      onCreateTeamChange={() => {}}
      isTeamContextReady
      canSelectCreateTeam={false}
      isCreatingSession={false}
      onCreateSession={() => {}}
      onSend={vi.fn()}
    />,
    { queryClient: client },
  );
}

function findCard() {
  return screen.findByRole("region", { name: "Acme is yours" });
}

/** Once everything Home asked for is answered, the card would be there too. */
async function expectNoCard() {
  await waitFor(() => {
    expect(screen.getByText("Nothing needs you right now")).toBeDefined();
    expect(client.isFetching()).toBe(0);
  });
  expect(screen.queryByText("Acme is yours")).toBeNull();
}

function field(card: HTMLElement) {
  return within(card).getByLabelText<HTMLInputElement>(
    "Email address to invite",
  );
}

function inviteButton(card: HTMLElement) {
  return within(card).getByRole<HTMLButtonElement>("button", {
    name: "Invite",
  });
}

async function invite(card: HTMLElement, email: string) {
  await userEvent.type(field(card), email);
  await userEvent.click(inviteButton(card));
}

function words(card: HTMLElement) {
  return normalizeWhitespace(card);
}

beforeEach(() => {
  vi.setSystemTime(NOW);
  vi.stubEnv("NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS", "true");
  window.localStorage.clear();
  toast.mockClear();
  me.id = "user-nora";
  viewport.isPhone = false;
  plan = PLAN;
  members = [NORA];
  invitations = [];
  createdAt = "2026-12-21T17:00:00Z";
  sent = [];
  listed = 0;
  datesRead = 0;
  useOrgTeamStore.setState({
    ...useOrgTeamStore.getInitialState(),
    activeOrgID: ORG,
    orgs: [
      {
        id: ORG,
        name: "Acme",
        slug: "acme",
        avatarUrl: null,
        isPersonal: false,
        memberCount: 1,
      },
    ],
    isLoaded: true,
    isOrgOpen: true,
  });
  server.use(
    http.get(/\/api\/proxy\/api\/home(?:\?.*)?$/, () =>
      HttpResponse.json(makeDashboard([])),
    ),
    getGetV2GetOrganizationPlanMockHandler(() => plan),
    getGetV2ListOrganizationMembersMockHandler(() => {
      listed += 1;
      return members;
    }),
    getGetV2ListPendingInvitationsMockHandler(() => invitations),
    getGetV2ListPendingInvitationsForCurrentUserMockHandler([]),
    getGetV2GetOrganizationDetailsMockHandler(() => {
      datesRead += 1;
      return {
        id: ORG,
        name: "Acme",
        slug: "acme",
        avatar_url: null,
        description: null,
        is_personal: false,
        member_count: 1,
        created_at: new Date(createdAt),
      };
    }),
  );
});

afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllEnvs();
});

describe("who sees the owner's card, and when", () => {
  it("greets the owner of a new organization with its plan and free seats", async () => {
    openHome();
    const card = await findCard();

    expect(words(card)).toContain("Team plan · last day Jun 30, 2027");
    expect(words(card)).toContain("Who's joining you?14 of 15 seats free");
    expect(field(card).placeholder).toBe("teammate@acme.com");
    expect(
      within(card)
        .getByRole("link", { name: "Add a logo" })
        .getAttribute("href"),
    ).toBe("/settings/organization?edit=1");
    expect(
      within(card)
        .getByRole("link", { name: "Make a first team" })
        .getAttribute("href"),
    ).toBe("/teams?new=1");
  });

  it.each([
    ["an admin", ADA],
    ["a billing manager", BILL],
  ])("shows %s nothing", async (_role, person) => {
    me.id = person.user_id;
    members = [NORA, person];
    openHome();
    await waitFor(() => expect(listed).toBeGreaterThan(0));

    await expectNoCard();
  });

  it("shows a member nothing, and asks for no list on their behalf", async () => {
    me.id = MO.user_id;
    members = [NORA, MO];
    plan = { ...PLAN, can_renew: false, seats: null, seats_in_use: null };
    openHome();

    await expectNoCard();
    expect(listed).toBe(0);
  });

  it("shows nothing in a personal organization", async () => {
    useOrgTeamStore.setState((state) => ({
      orgs: state.orgs.map((org) => ({ ...org, isPersonal: true })),
    }));
    openHome();

    await expectNoCard();
  });

  it.each([
    ["the plan has ended", { state: "ended" }, "2026-12-21T17:00:00Z"],
    ["there is no plan", { state: "none" }, "2026-12-21T17:00:00Z"],
    [
      "the plan is in its grace days",
      { state: "grace" },
      "2026-12-21T17:00:00Z",
    ],
    ["no seat is free", { seats_in_use: 15 }, "2026-12-21T17:00:00Z"],
    [
      "it is a week old with three seats taken",
      { seats_in_use: 3 },
      "2026-12-15T16:00:00Z",
    ],
  ] as const)("shows nothing once %s", async (_case, change, created) => {
    plan = { ...PLAN, ...change };
    createdAt = created;
    openHome();
    await waitFor(() => expect(datesRead).toBeGreaterThan(0));

    await expectNoCard();
  });

  it("still offers an old organization with fewer than three seats taken", async () => {
    plan = { ...PLAN, seats_in_use: 2 };
    createdAt = "2026-01-01T00:00:00Z";
    openHome();

    expect(await findCard()).toBeDefined();
  });

  it("says nothing of plans or seats on a server without payments", async () => {
    plan = {
      ...PLAN,
      state: "not_required",
      tier: null,
      ends_at: null,
      seats: null,
      seats_in_use: null,
    };
    openHome();
    const card = await findCard();

    expect(words(card)).not.toMatch(/plan|seat/i);
    expect(inviteButton(card)).toBeDefined();
  });

  it("stays hidden for good on this device", async () => {
    const first = openHome();
    await userEvent.click(
      within(await findCard()).getByRole("button", { name: "Hide" }),
    );
    expect(screen.queryByText("Acme is yours")).toBeNull();
    first.unmount();

    openHome();
    await expectNoCard();
  });

  it("starts folded on a phone while an invitation's bar shows", async () => {
    viewport.isPhone = true;
    server.use(
      getGetV2ListPendingInvitationsForCurrentUserMockHandler([
        {
          id: "inv-northwind",
          org_id: "org-northwind",
          org_name: "Northwind",
          org_slug: "northwind",
          is_admin: false,
          is_billing_manager: false,
          expires_at: new Date("2026-12-28T17:00:00Z"),
          created_at: new Date("2026-12-21T17:00:00Z"),
        },
      ]),
    );
    openHome();

    const folded = await screen.findByRole("button", {
      name: "Acme is yours Who's joining you? 14 of 15 seats free",
    });
    await userEvent.click(folded);
    expect(field(await findCard())).toBeDefined();
  });
});

describe("inviting from the owner's card", () => {
  it("invites one person as a member, and asks who else", async () => {
    mockSending();
    openHome();
    const card = await findCard();
    await invite(card, "mei.tanaka@acme.com");

    expect(
      await within(card).findByText(
        "mei.tanaka@acme.com is invited. They have until Mon, Dec 28.",
      ),
    ).toBeDefined();
    expect(sent).toEqual([
      {
        org: ORG,
        create: {
          email: "mei.tanaka@acme.com",
          is_admin: false,
          is_billing_manager: false,
          team_ids: [],
        },
      },
    ]);
    await waitFor(() =>
      expect(words(card)).toContain("Who else?13 of 15 seats free"),
    );
    expect(field(card).value).toBe("");
  });

  it("sends with Enter, and keeps every letter as it is typed", async () => {
    mockSending();
    openHome();
    const card = await findCard();
    await expectTypingKept(field(card), "sam@acme.com");
    await userEvent.type(field(card), "{Enter}");

    await waitFor(() => expect(sent).toHaveLength(1));
  });

  it.each([
    ["nora@acme.com", "Already a member"],
    ["NORA@acme.com", "Already a member"],
    ["waits@acme.com", "Invited, 6 days left"],
    ["tomorrow@acme.com", "Invited, ends tomorrow"],
  ])("answers beside %s and sends nothing", async (email, answer) => {
    mockSending();
    invitations = [
      invitation("waits@acme.com"),
      invitation("tomorrow@acme.com", {
        expires_at: new Date("2026-12-23T17:00:00Z"),
      }),
    ];
    openHome();
    const card = await findCard();
    await userEvent.type(field(card), email);

    expect(within(card).getAllByText(answer).length).toBeGreaterThan(0);
    expect(inviteButton(card).disabled).toBe(true);
    await userEvent.type(field(card), "{Enter}");
    expect(sent).toEqual([]);
  });

  it("calls a half address wrong only once it is left", async () => {
    openHome();
    const card = await findCard();
    await userEvent.type(field(card), "mei.tanaka@acme");
    expect(words(card)).not.toContain("Not a valid address");

    await userEvent.tab();
    expect(words(card)).toContain("Not a valid address");
    await userEvent.type(field(card), ".com");
    expect(words(card)).not.toContain("Not a valid address");
  });

  it.each([
    ["sends one that ran out again", {}, { resend: "inv-back@acme.com" }],
    [
      "replaces one that ran out and gave a role",
      { is_admin: true },
      {
        org: ORG,
        create: {
          email: "back@acme.com",
          is_admin: false,
          is_billing_manager: false,
          team_ids: [],
        },
      },
    ],
  ])("%s", async (_case, role, expected) => {
    mockSending();
    invitations = [
      invitation("back@acme.com", {
        expires_at: new Date("2026-12-20T17:00:00Z"),
        ...role,
      }),
    ];
    openHome();
    const card = await findCard();
    await userEvent.type(field(card), "back@acme.com");
    expect(words(card)).toContain("Invited before. Sends a new one");
    await userEvent.click(inviteButton(card));

    await waitFor(() => expect(sent).toEqual([expected]));
  });

  it("hands over the link when the email couldn't go", async () => {
    mockSending({ email_sent: false });
    const user = userEvent.setup();
    openHome();
    const card = await findCard();
    await invite(card, "mei@acme.com");

    expect(
      await within(card).findByText(
        "mei@acme.com is invited, but we couldn't email it. Send the link yourself.",
      ),
    ).toBeDefined();
    await user.click(within(card).getByRole("button", { name: "Copy link" }));
    expect(await navigator.clipboard.readText()).toBe(
      "https://platform.example.com/org/invite/tok-1",
    );
  });

  it("stays after the last seat goes, and asks for more", async () => {
    mockSending();
    plan = { ...PLAN, seats_in_use: 14 };
    openHome();
    const card = await findCard();
    await invite(card, "last@acme.com");

    expect(
      await within(card).findByText("All 15 seats are taken"),
    ).toBeDefined();
    expect(within(card).queryByLabelText("Email address to invite")).toBeNull();
    const href = within(card)
      .getByRole("link", { name: "Ask for more seats" })
      .getAttribute("href");
    const mail = new URL(href ?? "");
    expect(mail.pathname).toBe("sales@agpt.co");
    expect(mail.searchParams.get("subject")).toBe(
      "Acme: 5 more seats on our Team plan",
    );
    expect(mail.searchParams.get("body")).toContain(
      "We'd like 5 more seats, 20 in all.",
    );
  });

  it("says so when somebody else took the last seat", async () => {
    server.use(
      http.post("/api/proxy/api/orgs/:orgId/invitations", () => {
        plan = { ...plan, seats_in_use: 15 };
        return HttpResponse.json(
          { detail: "All 15 seats on this organization's plan are taken." },
          { status: 409 },
        );
      }),
    );
    openHome();
    const card = await findCard();
    await invite(card, "owen@acme.com");

    expect(await within(card).findByText("0 of 15 seats free")).toBeDefined();
    expect(words(card)).toContain("No seat left");
    expect(field(card).value).toBe("owen@acme.com");
    expect(
      within(card).getByRole("link", { name: "Ask for more seats" }),
    ).toBeDefined();
    expect(toast).not.toHaveBeenCalled();
  });

  it("gives the server's reason for any other refusal, and keeps the address", async () => {
    server.use(
      http.post("/api/proxy/api/orgs/:orgId/invitations", () =>
        HttpResponse.json({ detail: "Too many invitations" }, { status: 429 }),
      ),
    );
    openHome();
    const card = await findCard();
    await invite(card, "owen@acme.com");

    await waitFor(() =>
      expect(toast).toHaveBeenCalledWith(
        expect.objectContaining({ description: "Too many invitations" }),
      ),
    );
    expect(field(card).value).toBe("owen@acme.com");
  });
});
