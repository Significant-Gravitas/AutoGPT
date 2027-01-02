import { getGetV2GetPersonalOrganizationContextQueryKey } from "@/app/api/__generated__/endpoints/orgs/orgs";
import {
  getGetV2GetOrganizationPlanMockHandler,
  getGetV2GetOrganizationPlanStatusMockHandler,
  getGetV2GetPersonalOrganizationContextMockHandler,
  getGetV2GetPersonalOrganizationContextResponseMock,
  getGetV2ListOrganizationMembersMockHandler,
} from "@/app/api/__generated__/endpoints/orgs/orgs.msw";
import { getGetV2ListPendingInvitationsForCurrentUserQueryKey } from "@/app/api/__generated__/endpoints/invitations/invitations";
import { getGetV2ListPendingInvitationsForCurrentUserMockHandler } from "@/app/api/__generated__/endpoints/invitations/invitations.msw";
import { getGetPlatformConfigMockHandler } from "@/app/api/__generated__/endpoints/platform-config/platform-config.msw";
import type { OrgMemberResponse } from "@/app/api/__generated__/models/orgMemberResponse";
import type { OrgPlanStatus } from "@/app/api/__generated__/models/orgPlanStatus";
import type { OrgPlanResponse } from "@/app/api/__generated__/models/orgPlanResponse";
import type { UserInvitationResponse } from "@/app/api/__generated__/models/userInvitationResponse";
import { HOME_SCROLLER } from "@/app/(platform)/copilot/helpers/floatingControlsBand";
import { SidebarUserActions } from "@/components/layout/AppSidebar/components/SidebarUserActions/SidebarUserActions";
import { SidebarProvider } from "@/components/molecules/Sidebar/Sidebar";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import { server } from "@/mocks/mock-server";
import { type Org, useOrgTeamStore } from "@/services/org-team/store";
import {
  act,
  fireEvent,
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { QueryClient } from "@tanstack/react-query";
import {
  afterEach,
  beforeEach,
  expect,
  onTestFinished,
  test,
  vi,
} from "vitest";

const page = vi.hoisted(() => ({ pathname: "/library", search: "" }));
vi.mock("next/navigation", async (importOriginal) => ({
  ...(await importOriginal<typeof import("next/navigation")>()),
  usePathname: () => page.pathname,
  useSearchParams: () => new URLSearchParams(page.search),
  useRouter: () => ({ push: vi.fn(), replace: vi.fn(), prefetch: vi.fn() }),
}));

vi.mock("@/components/layout/Navbar/components/Wallet/Wallet", () => ({
  Wallet: () => <div data-testid="wallet" />,
}));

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
  slug: "northwind",
  memberCount: 7,
};
const OWN: Org = {
  ...ACME,
  id: "org-own",
  name: "nicholas's organization",
  slug: "nicholas",
  isPersonal: true,
  memberCount: 1,
};
const BRIGHTBOOKS: UserInvitationResponse = {
  id: "inv-brightbooks",
  org_id: "org-brightbooks",
  org_name: "Brightbooks",
  org_slug: "brightbooks",
  is_admin: false,
  is_billing_manager: false,
  expires_at: new Date("2027-01-11T17:00:00Z"),
  created_at: new Date("2027-01-04T17:00:00Z"),
};
const GLOBEX: UserInvitationResponse = {
  ...BRIGHTBOOKS,
  id: "inv-globex",
  org_id: "org-globex",
  org_name: "Globex",
  is_admin: true,
  expires_at: new Date("2027-01-09T17:00:00Z"),
};
const ASK =
  "Ask for a team planTo work with other people. We set it up with you.";
const ME = "user-nicholas";
const DESKTOP_WIDTH = window.innerWidth;
let queryClient: QueryClient;
const TODAY = new Date("2026-12-23T12:00:00Z");

function inPlaces(active: Org | null, orgs: Org[], isLoaded = true) {
  useOrgTeamStore.setState({
    activeOrgID: active?.id ?? null,
    personalOrgID: OWN.id,
    orgs,
    isLoaded,
  });
}

function iAm(role: Partial<OrgMemberResponse>) {
  server.use(
    getGetV2ListOrganizationMembersMockHandler([
      {
        id: "m-1",
        user_id: ME,
        email: "nicholas@acme.com",
        name: "Nicholas",
        is_owner: false,
        is_admin: false,
        is_billing_manager: false,
        is_you: true,
        joined_at: TODAY,
        ...role,
      },
    ]),
  );
}

// As the server answers someone who can renew the plan, or a member, whom it
// tells neither the seats nor the coming last day.
function planIs(plan: Partial<OrgPlanResponse>) {
  server.use(
    getGetV2GetOrganizationPlanMockHandler({
      org_id: ACME.id,
      state: "active",
      tier: "BUSINESS",
      ends_at: null,
      full_access_until: null,
      seats: null,
      owner_name: "Nicholas",
      can_renew: false,
      seats_in_use: null,
      ...plan,
    }),
  );
}

function planStandsAt(status: Partial<OrgPlanStatus>) {
  server.use(
    getGetV2GetOrganizationPlanStatusMockHandler({
      state: "none",
      ends_at: null,
      full_access_until: null,
      org_id: ACME.id,
      org_name: ACME.name,
      owner_name: null,
      can_renew: false,
      ...status,
    }),
  );
}

function iAmInvited(...invitations: UserInvitationResponse[]) {
  server.use(
    getGetV2ListPendingInvitationsForCurrentUserMockHandler(invitations),
  );
}

function mayCreate(
  can_create_organization: boolean,
  isPlanReady: boolean | null = false,
) {
  server.use(
    getGetV2GetPersonalOrganizationContextMockHandler(
      getGetV2GetPersonalOrganizationContextResponseMock({
        can_create_organization,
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

async function openMenu({ isPhone = false } = {}) {
  if (isPhone) window.innerWidth = 390;
  queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false, retryDelay: 0 } },
  });
  render(
    <SidebarProvider>
      <SidebarUserActions />
    </SidebarProvider>,
    { queryClient },
  );
  // The person's rows need their profile.
  await screen.findByTestId("wallet");
  await userEvent.click(
    screen.getByRole("button", { name: /^Open profile menu/ }),
  );
  return screen.findByTestId("account-menu-popover");
}

function card() {
  return screen.getByTestId("account-menu-place");
}

// As a person reads them: a space that doesn't break is a space.
function words(elements: HTMLElement[]) {
  return elements.map((element) => element.textContent?.replace(/\s/g, " "));
}

// The links about the person, before "What's new" and the docs.
function ownLinks(menu: HTMLElement) {
  const activity = within(menu).getByTestId("account-menu-activity-trigger");
  return words(within(activity.closest("ul")!).getAllByRole("link"));
}

function rows() {
  return words(
    within(screen.getByRole("group", { name: "Switch to" })).getAllByRole(
      "button",
    ),
  );
}

beforeEach(() => {
  vi.useFakeTimers({ toFake: ["Date"] });
  vi.setSystemTime(TODAY);
  vi.stubEnv("NEXT_PUBLIC_BEHAVE_AS", "CLOUD");
  process.env.NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS = "true";
  useAuthStore.setState({
    user: {
      id: ME,
      email: "nicholas@acme.com",
      user_metadata: { name: "Nicholas" },
    },
    hasLoadedUser: true,
    isUserLoading: false,
  });
  server.use(
    getGetPlatformConfigMockHandler({ payment_enabled: true }),
    http.get("*/api/store/profile", () =>
      HttpResponse.json({
        username: "nicholas",
        name: "Nicholas",
        avatar_url: "",
      }),
    ),
  );
  iAm({ is_owner: true });
  planIs({ can_renew: true, seats: 15, seats_in_use: 14 });
  planStandsAt({});
  mayCreate(true);
  iAmInvited();
});

afterEach(() => {
  Object.assign(page, { pathname: "/library", search: "" });
  window.innerWidth = DESKTOP_WIDTH;
  vi.useRealTimers();
  vi.unstubAllEnvs();
  delete process.env.NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS;
  useAuthStore.setState({ user: null });
  useOrgTeamStore.setState({ activeOrgID: null, orgs: [], isLoaded: false });
  window.localStorage.clear();
});

test("an owner sees their organization first, then where else they can go, then what is their own", async () => {
  inPlaces(ACME, [OWN, ACME, NORTHWIND]);
  const menu = await openMenu();

  expect(await within(card()).findByText("You're the owner")).toBeDefined();
  expect(
    await within(card()).findByText("Team plan · 14 of 15 seats taken"),
  ).toBeDefined();
  expect(
    within(card())
      .getByRole("link", { name: "Acme settings" })
      .getAttribute("href"),
  ).toBe("/settings/organization?tab=members");
  expect(
    within(card())
      .getByRole("link", { name: "Invite people" })
      .getAttribute("href"),
  ).toBe("/settings/organization?tab=members&invite=1");

  await screen.findByTestId("start-organization-row");
  expect(rows()).toEqual([
    "NNorthwind7 members",
    expect.stringMatching(/NicholasPersonal · just you$/),
    ASK,
  ]);
  expect(within(menu).getByText("Nicholas · nicholas@acme.com")).toBeDefined();
  expect(ownLinks(menu)).toEqual(["Your settings"]);
});

const MEMBERS_PLAN = "Team plan · 12 members";
const SEATS = "Team plan · 14 of 15 seats taken";

test.each([
  {
    who: "an admin",
    role: { is_admin: true },
    renews: true,
    says: "You're an admin",
    line: SEATS,
    links: ["Acme settings", "Invite people"],
  },
  {
    who: "an admin who also manages billing",
    role: { is_admin: true, is_billing_manager: true },
    renews: true,
    says: "You're an admin and billing manager",
    line: SEATS,
    links: ["Acme settings", "Invite people"],
  },
  {
    who: "a billing manager",
    role: { is_billing_manager: true },
    renews: true,
    says: "You're a billing manager",
    line: SEATS,
    links: ["Acme settings", "Billing"],
  },
  {
    who: "a member",
    role: {},
    renews: false,
    says: "You're a member",
    line: MEMBERS_PLAN,
    links: ["Acme settings"],
  },
])(
  "$who reads what they are, and gets the buttons that go with it",
  async ({ role, renews, says, line, links }) => {
    iAm(role);
    planIs(renews ? { can_renew: true, seats: 15, seats_in_use: 14 } : {});
    inPlaces(ACME, [OWN, ACME]);
    await openMenu();

    expect(await within(card()).findByText(says)).toBeDefined();
    expect(await within(card()).findByText(line)).toBeDefined();
    expect(words(within(card()).getAllByRole("link"))).toEqual(links);
  },
);

test.each([
  {
    plan: { state: "ended", ends_at: new Date("2026-12-21T00:00:00Z") },
    line: "Plan ended Dec 20 · 12 members",
    canInvite: false,
  },
  {
    plan: { state: "grace", ends_at: new Date("2026-12-21T00:00:00Z") },
    line: "Plan ended Dec 20 · 12 members",
    canInvite: true,
  },
  {
    plan: { state: "none", tier: null },
    line: "No plan yet · 12 members",
    canInvite: false,
  },
  {
    plan: { state: "ended", ends_at: null, seats: 15, seats_in_use: 14 },
    line: "Plan ended · 12 members",
    canInvite: false,
  },
  {
    plan: { state: "canceled", seats: 15, seats_in_use: 14 },
    line: "Plan canceled · 12 members",
    canInvite: false,
  },
  {
    plan: { state: "not_required", tier: null },
    line: "12 members",
    canInvite: true,
  },
] as const)(
  "says '$line', and invites only where the server lets it",
  async ({ plan, line, canInvite }) => {
    planIs({ can_renew: true, ...plan });
    inPlaces(ACME, [OWN, ACME]);
    await openMenu();

    expect(await within(card()).findByText(line)).toBeDefined();
    await within(card()).findByText("You're the owner");
    if (canInvite) {
      expect(
        within(card()).getByRole("link", { name: "Invite people" }),
      ).toBeDefined();
      expect(within(card()).queryByText("Needs a plan")).toBeNull();
    } else {
      expect(
        within(card())
          .getByRole("button", { name: "Invite people" })
          .hasAttribute("disabled"),
      ).toBe(true);
      expect(within(card()).getByText("Needs a plan")).toBeDefined();
    }
  },
);

test.each([
  { who: "the owner", role: { is_owner: true }, seats: 15, seats_in_use: 14 },
  { who: "a member", role: {}, seats: null, seats_in_use: null },
])(
  "$who reads the plan's last day while the server warns of it",
  async ({ role, seats, seats_in_use }) => {
    iAm(role);
    planIs({ seats, seats_in_use });
    planStandsAt({
      state: "ending",
      ends_at: new Date("2027-01-01T00:00:00Z"),
    });
    inPlaces(ACME, [OWN, ACME]);
    await openMenu();

    expect(
      await within(card()).findByText(
        "Team plan, last day Thu, Dec 31 · 12 members",
      ),
    ).toBeDefined();
  },
);

test("the way to settings stays when the role and the plan can't be read", async () => {
  server.use(
    http.get("*/api/orgs/:id/members", () =>
      HttpResponse.json({ detail: "down" }, { status: 500 }),
    ),
    http.get("*/api/orgs/:id/plan", () =>
      HttpResponse.json({ detail: "down" }, { status: 500 }),
    ),
  );
  inPlaces(ACME, [OWN, ACME]);
  await openMenu();

  expect(await within(card()).findByText("12 members")).toBeDefined();
  // The role has failed too, once nothing in the card is on its way.
  await waitFor(() =>
    expect(card().querySelector(".animate-pulse")).toBeNull(),
  );
  await waitFor(() =>
    expect(words(within(card()).getAllByRole("link"))).toEqual([
      "Acme settings",
    ]),
  );
  expect(within(card()).queryByText(/^You're/)).toBeNull();
});

test("an ended plan turns inviting off even when the plan itself can't be read", async () => {
  server.use(
    http.get("*/api/orgs/:id/plan", () =>
      HttpResponse.json({ detail: "down" }, { status: 500 }),
    ),
  );
  planStandsAt({ state: "ended", ends_at: new Date("2026-12-21T00:00:00Z") });
  inPlaces(ACME, [OWN, ACME]);
  await openMenu();

  expect(await within(card()).findByText("Needs a plan")).toBeDefined();
  expect(
    within(card())
      .getByRole("button", { name: "Invite people" })
      .hasAttribute("disabled"),
  ).toBe(true);
});

test("in their own place the card is the person, and every organization is one press away", async () => {
  inPlaces(OWN, [OWN, ACME, NORTHWIND]);
  const menu = await openMenu();

  expect(ownLinks(menu)).toEqual(["Profile", "Settings", "Billing"]);
  expect(within(card()).getByText("Nicholas")).toBeDefined();
  expect(within(card()).getByText("Personal · just you")).toBeDefined();
  expect(within(card()).queryByRole("link")).toBeNull();
  await screen.findByTestId("start-organization-row");
  expect(rows()).toEqual(["AAcme12 members", "NNorthwind7 members", ASK]);
});

test("picking a place opens it and closes the menu", async () => {
  inPlaces(ACME, [OWN, ACME, NORTHWIND]);
  await openMenu();

  await userEvent.click(screen.getByRole("button", { name: /^Northwind/ }));

  expect(useOrgTeamStore.getState().activeOrgID).toBe(NORTHWIND.id);
  await waitFor(() =>
    expect(screen.queryByTestId("account-menu-popover")).toBeNull(),
  );
});

test("names that start alike get two letters, and namesakes say when each was made", async () => {
  inPlaces(ACME, [
    OWN,
    ACME,
    { ...ACME, id: "org-ae", name: "Acme Europe", memberCount: 9 },
    { ...ACME, id: "org-b", name: "Brightbooks", memberCount: 3 },
    { ...NORTHWIND, createdAt: "2026-03-09T12:00:00Z" },
    {
      ...NORTHWIND,
      id: "org-n2",
      memberCount: 1,
      createdAt: "2025-11-12T12:00:00Z",
    },
  ]);
  await openMenu();

  expect(rows().slice(0, 4)).toEqual([
    "AEAcme Europe9 members",
    "BBrightbooks3 members",
    "NONorthwind7 members · created Mar 9",
    "NONorthwind1 member · created Nov 12, 2025",
  ]);
  expect(within(card()).getByText("AC")).toBeDefined();
});

test("a name too long for a button stands whole in the card alone", async () => {
  const name = "Northwind Research and Development";
  inPlaces({ ...ACME, name }, [OWN, { ...ACME, name }]);
  await openMenu();

  expect(within(card()).getByText(name)).toBeDefined();
  expect(
    within(card()).getByRole("link", { name: "Organization settings" }),
  ).toBeDefined();
});

test.each([
  [
    "with a plan that waits",
    true,
    true,
    "Create organizationYour team plan is ready.",
  ],
  ["with no plan", true, false, ASK],
  ["with no plan, though they may not create one", false, false, ASK],
])(
  "the last row says what the person can do, %s",
  async (_, canCreate, isPlanReady, words) => {
    mayCreate(canCreate, isPlanReady);
    inPlaces(ACME, [OWN, ACME]);
    await openMenu();

    await screen.findByTestId("start-organization-row");
    expect(rows().at(-1)).toBe(words);
  },
);

test("without payments it creates an organization, only while the server lets them", async () => {
  server.use(getGetPlatformConfigMockHandler({ payment_enabled: false }));
  inPlaces(ACME, [OWN, ACME]);
  await openMenu();
  await screen.findByTestId("start-organization-row");
  expect(rows().at(-1)).toBe("Create organization");

  mayCreate(false);
  await queryClient.invalidateQueries({
    queryKey: getGetV2GetPersonalOrganizationContextQueryKey(),
  });

  await waitFor(() =>
    expect(screen.queryByTestId("start-organization-row")).toBeNull(),
  );
});

test("without payments doesn't offer to create an organization when the server doesn't say", async () => {
  server.use(
    getGetPlatformConfigMockHandler({ payment_enabled: false }),
    http.get("*/api/orgs/default", () =>
      HttpResponse.json({ detail: "error" }, { status: 500 }),
    ),
  );
  inPlaces(ACME, [OWN, ACME]);
  await openMenu();

  await waitFor(() => expect(queryClient.isFetching()).toBe(0));
  expect(screen.queryByTestId("start-organization-row")).toBeNull();
});

test.each([
  ["asks for a plan", false, "No team plan is set up for you yet"],
  ["starts with the plan that waits", true, "Your team plan is ready"],
])("the last row opens the dialog that %s", async (_, isPlanReady, name) => {
  mayCreate(true, isPlanReady);
  inPlaces(ACME, [OWN, ACME]);
  await openMenu();

  await userEvent.click(await screen.findByTestId("start-organization-row"));

  expect(await screen.findByRole("dialog", { name })).toBeDefined();
});

test("an organization created from the menu opens, and its dialog is gone", async () => {
  mayCreate(true, true);
  const sent: unknown[] = [];
  server.use(
    http.post("*/api/orgs", async ({ request }) => {
      sent.push(await request.json());
      return HttpResponse.json({
        id: "org-labs",
        name: "Acme Labs",
        slug: "acme-labs",
        is_personal: false,
        member_count: 1,
      });
    }),
  );
  inPlaces(ACME, [OWN, ACME]);
  await openMenu();
  await userEvent.click(await screen.findByTestId("start-organization-row"));
  const dialog = await screen.findByRole("dialog", {
    name: "Your team plan is ready",
  });
  await userEvent.type(
    within(dialog).getByLabelText("Organization name"),
    "Acme Labs",
  );
  await userEvent.click(
    within(dialog).getByRole("button", { name: "Create Acme Labs" }),
  );

  await waitFor(() =>
    expect(useOrgTeamStore.getState().activeOrgID).toBe("org-labs"),
  );
  await waitFor(() =>
    expect(screen.queryByLabelText("Organization name")).toBeNull(),
  );
  expect(sent).toMatchObject([
    { for_team_plan: true, team_plan_version: "as-shown" },
  ]);
});

test.each([
  ["the server couldn't read it", () => mayCreate(true, null)],
  [
    "the answer is an error",
    () =>
      server.use(
        http.get("*/api/orgs/default", () =>
          HttpResponse.json({ detail: "error" }, { status: 500 }),
        ),
      ),
  ],
])("a plan isn't taken for none when %s", async (_, fail) => {
  fail();
  inPlaces(ACME, [OWN, ACME]);
  await openMenu();
  await waitFor(() => expect(queryClient.isFetching()).toBe(0));
  expect(screen.queryByTestId("start-organization-row")).toBeNull();

  mayCreate(true);
  await queryClient.invalidateQueries({
    queryKey: getGetV2GetPersonalOrganizationContextQueryKey(),
  });

  expect(words([await screen.findByTestId("start-organization-row")])).toEqual([
    ASK,
  ]);
});

test("a long line is cut, but what the last row offers is read whole", async () => {
  mayCreate(true);
  inPlaces(ACME, [OWN, ACME, NORTHWIND]);
  await openMenu();
  const offer = await screen.findByText(/^To work with other people/);

  expect(offer.classList.contains("truncate")).toBe(false);
  expect(screen.getByText("7 members").classList.contains("truncate")).toBe(
    true,
  );
});

test("the button doesn't speak of a plan that the menu doesn't show", async () => {
  server.use(getGetPlatformConfigMockHandler({ payment_enabled: false }));
  mayCreate(true, true);
  inPlaces(ACME, [OWN, ACME]);
  await openMenu();

  expect(words([await screen.findByTestId("start-organization-row")])).toEqual([
    "Create organization",
  ]);
  expect(
    screen.queryByRole("button", { name: /Your team plan is ready\.$/ }),
  ).toBeNull();
});

test("the dialog stays while its row goes, here for an invitation that arrives", async () => {
  mayCreate(true);
  inPlaces(OWN, [OWN]);
  await openMenu();
  await userEvent.click(await screen.findByTestId("start-organization-row"));
  const company =
    await screen.findByLabelText<HTMLInputElement>("Company name");
  await userEvent.type(company, "Acme Labs");

  iAmInvited(BRIGHTBOOKS);
  await queryClient.invalidateQueries({
    queryKey: getGetV2ListPendingInvitationsForCurrentUserQueryKey(),
  });

  await waitFor(() =>
    expect(screen.queryByTestId("start-organization-row")).toBeNull(),
  );
  expect(screen.getByLabelText<HTMLInputElement>("Company name").value).toBe(
    "Acme Labs",
  );
});

test("the invited aren't told to ask for a plan, but hear of one that is ready", async () => {
  iAmInvited(BRIGHTBOOKS);
  inPlaces(OWN, [OWN]);
  await openMenu();
  await screen.findByTestId("invitation-row");
  await waitFor(() => expect(queryClient.isFetching()).toBe(0));
  expect(screen.queryByTestId("start-organization-row")).toBeNull();

  mayCreate(true, true);
  await queryClient.invalidateQueries({
    queryKey: getGetV2GetPersonalOrganizationContextQueryKey(),
  });

  expect(
    (await screen.findByTestId("start-organization-row")).textContent,
  ).toContain("Your team plan is ready.");
});

test("shows rows on their way while the organizations load", async () => {
  inPlaces(null, [], false);
  await openMenu();

  expect(
    screen.getByRole("status", { name: "Loading your organizations" }),
  ).toBeDefined();
  expect(within(card()).getByText("Nicholas")).toBeDefined();
  expect(within(card()).queryByText("Personal · just you")).toBeNull();
});

test.each([
  ["couldn't load", true],
  ["are still loading", false],
])(
  "while the organizations %s, the button speaks of the invitation alone, as the menu does",
  async (_, isLoaded) => {
    mayCreate(true, true);
    iAmInvited(BRIGHTBOOKS);
    inPlaces(null, [], isLoaded);
    await openMenu();
    expect(await screen.findByTestId("invitation-row")).toBeDefined();
    await waitFor(() => expect(queryClient.isFetching()).toBe(0));
    expect(screen.queryByTestId("start-organization-row")).toBeNull();
    const button = screen.getByTestId("profile-popout-menu-trigger");
    expect(button.getAttribute("aria-label")).toMatch(
      /^Open profile menu[^.]*\. An invitation is waiting\.$/,
    );

    act(() => inPlaces(ACME, [OWN, ACME]));

    expect(await screen.findByTestId("start-organization-row")).toBeDefined();
    expect(button.getAttribute("aria-label")).toMatch(
      /An invitation is waiting\. Your team plan is ready\.$/,
    );
  },
);

test("says when the organizations couldn't load, and asks again", async () => {
  inPlaces(null, []);
  const retries = useOrgTeamStore.getState().lookupRetries;
  await openMenu();

  expect(screen.getByText("Couldn't load your organizations.")).toBeDefined();
  expect(within(card()).getByText("Personal · just you")).toBeDefined();
  await userEvent.click(screen.getByRole("button", { name: "Try again" }));

  expect(useOrgTeamStore.getState().lookupRetries).toBe(retries + 1);
  expect(
    await screen.findByRole("status", { name: "Loading your organizations" }),
  ).toBeDefined();
});

test("doesn't place somebody in their own account while requests name an organization the list couldn't", async () => {
  inPlaces(null, []);
  useOrgTeamStore.setState({ activeOrgID: ACME.id });
  await openMenu();

  expect(screen.getByText("Couldn't load your organizations.")).toBeDefined();
  expect(within(card()).getByText("Nicholas")).toBeDefined();
  expect(within(card()).queryByText("Personal · just you")).toBeNull();
});

const THEIRS: Org = { ...OWN, id: "org-theirs", name: "Priya's organization" };

test("lists somebody else's personal organization under its own name", async () => {
  inPlaces(ACME, [THEIRS, OWN, ACME]);
  await openMenu();

  expect(rows().slice(0, 2)).toEqual([
    "PPriya's organization1 member",
    expect.stringMatching(/NicholasPersonal · just you$/),
  ]);
});

test("somebody else's personal organization, open, is not called the person's own", async () => {
  inPlaces(THEIRS, [THEIRS, OWN]);
  await openMenu();

  expect(within(card()).getByText(THEIRS.name)).toBeDefined();
  expect(await within(card()).findByText("You're the owner")).toBeDefined();
  expect(within(card()).queryByText("Personal · just you")).toBeNull();
});

test("takes no personal organization for the person's own until the server names it", async () => {
  inPlaces(ACME, [THEIRS, OWN, ACME, NORTHWIND]);
  useOrgTeamStore.setState({ personalOrgID: null });
  await openMenu();

  await screen.findByTestId("start-organization-row");
  expect(rows()).toEqual(["NNorthwind7 members", ASK]);
});

test("a personal organization, open, is nobody's in particular until it is known whose", async () => {
  inPlaces(OWN, [THEIRS, OWN, ACME]);
  useOrgTeamStore.setState({ personalOrgID: null });
  await openMenu();

  expect(within(card()).getByText(OWN.name)).toBeDefined();
  expect(within(card()).queryByText("Personal · just you")).toBeNull();
  expect(within(card()).queryByRole("link")).toBeNull();
});

test("the only personal organization in the list, with nobody else in it, is the person's own, with nothing asked", async () => {
  inPlaces(OWN, [OWN, ACME]);
  useOrgTeamStore.setState({ personalOrgID: null });
  await openMenu();

  expect(within(card()).getByText("Personal · just you")).toBeDefined();
  expect(card().getAttribute("aria-current")).toBe("true");
  expect(useOrgTeamStore.getState().missesPersonalOrg).toBe(false);
});

test("the only personal organization in the list, with somebody else in it, is whose the server says", async () => {
  const shared = { ...THEIRS, memberCount: 2 };
  inPlaces(shared, [shared, ACME]);
  useOrgTeamStore.setState({ personalOrgID: null });
  await openMenu();

  expect(within(card()).getByText(shared.name)).toBeDefined();
  expect(within(card()).queryByText("Personal · just you")).toBeNull();
  expect(useOrgTeamStore.getState().missesPersonalOrg).toBe(true);

  act(() => useOrgTeamStore.getState().setPersonalOrgID(OWN.id));

  expect(await within(card()).findByText("You're the owner")).toBeDefined();
  expect(card().textContent).toContain(shared.name);
  expect(within(card()).queryByText("Personal · just you")).toBeNull();
});

test("a menu opened before the list loaded places the person once it has", async () => {
  inPlaces(null, [], false);
  await openMenu();
  expect(within(card()).queryByText("Personal · just you")).toBeNull();

  act(() => {
    inPlaces(OWN, [OWN, ACME]);
    useOrgTeamStore.setState({ personalOrgID: null });
  });

  expect(await within(card()).findByText("Personal · just you")).toBeDefined();
  expect(card().getAttribute("aria-current")).toBe("true");
});

test("someone in no organization reads that they are on their own, and can ask for a plan", async () => {
  inPlaces(OWN, [OWN]);
  const menu = await openMenu();

  expect(within(card()).getByText("Nicholas")).toBeDefined();
  expect(within(card()).getByText("Personal · just you")).toBeDefined();
  expect(
    await screen.findByRole("button", { name: /^Ask for a team plan/ }),
  ).toBeDefined();
  expect(screen.queryByText("Switch to")).toBeNull();
  expect(ownLinks(menu)).toEqual(["Profile", "Settings", "Billing"]);
});

test("on a phone, with no chip, someone in no organization finds the same in their menu", async () => {
  inPlaces(OWN, [OWN]);
  const menu = await openMenu({ isPhone: true });

  expect(within(menu).getByTestId("account-menu-user-email")).toBeDefined();
  expect(within(menu).getByText("Personal")).toBeDefined();
  expect(
    await screen.findByRole("button", { name: /^Ask for a team plan/ }),
  ).toBeDefined();
  expect(ownLinks(menu)).toEqual(["Profile", "Settings", "Billing"]);
});

test("on a phone it is only about the person, because the page's chip switches", async () => {
  inPlaces(ACME, [OWN, ACME]);
  const menu = await openMenu({ isPhone: true });

  expect(within(menu).getByTestId("account-menu-user-email")).toBeDefined();
  expect(ownLinks(menu)).toEqual(["Your settings"]);
  expect(screen.queryByText("Switch to")).toBeNull();
});

test("on a phone it offers to load the organizations again, as there is no chip then", async () => {
  inPlaces(null, []);
  await openMenu({ isPhone: true });

  expect(screen.getByRole("button", { name: "Try again" })).toBeDefined();
});

test("on a phone it still switches when no place is open, as there is no chip then either", async () => {
  inPlaces(null, [OWN, ACME]);
  await openMenu({ isPhone: true });

  await userEvent.click(screen.getByRole("button", { name: /^Acme/ }));

  expect(useOrgTeamStore.getState().activeOrgID).toBe(ACME.id);
});

test("on a phone it switches in an open chat, which has no chip", async () => {
  Object.assign(page, { pathname: "/home", search: "sessionId=chat-1" });
  inPlaces(ACME, [OWN, ACME, NORTHWIND]);
  await openMenu({ isPhone: true });

  await userEvent.click(screen.getByRole("button", { name: /^Northwind/ }));

  expect(useOrgTeamStore.getState().activeOrgID).toBe(NORTHWIND.id);
});

test("on a phone it switches on a Home scrolled away from the chip, and not at its top", async () => {
  const scroller = document.createElement("div");
  scroller.dataset.slot = HOME_SCROLLER;
  document.body.append(scroller);
  onTestFinished(() => scroller.remove());
  page.pathname = "/home";
  inPlaces(ACME, [OWN, ACME]);
  await openMenu({ isPhone: true });
  expect(screen.queryByText("Switch to")).toBeNull();

  scroller.scrollTop = 200;
  fireEvent.scroll(scroller);
  expect(screen.getByRole("group", { name: "Switch to" })).toBeDefined();
});

test("on a phone nothing about places shows while they load", async () => {
  inPlaces(null, [], false);
  await openMenu({ isPhone: true });

  expect(screen.queryByText("Switch to")).toBeNull();
});

test("with organizations off, nothing about them shows", async () => {
  process.env.NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS = "false";
  inPlaces(OWN, [OWN]);
  const menu = await openMenu();

  expect(within(menu).getByTestId("account-menu-user-email")).toBeDefined();
  expect(screen.queryByText("Switch to")).toBeNull();
});

async function menuButton() {
  render(
    <SidebarProvider>
      <SidebarUserActions />
    </SidebarProvider>,
  );
  await screen.findByTestId("wallet");
  return screen.getByRole("button", { name: /^Open profile menu/ });
}

test.each([
  ["an organization", ACME, [OWN, ACME], "Open profile menu: Acme, Nicholas"],
  [
    "their own place",
    OWN,
    [OWN, ACME],
    "Open profile menu: Nicholas, Personal",
  ],
  [
    "somebody else's personal organization",
    THEIRS,
    [THEIRS, OWN],
    "Open profile menu: Priya's organization, Nicholas",
  ],
])(
  "the button says that the person is in %s",
  async (_, active, orgs, name) => {
    inPlaces(active, orgs);
    const button = await menuButton();

    await waitFor(() => expect(button.getAttribute("aria-label")).toBe(name));
    const [, words] = name.split(": ");
    for (const word of words.split(", ")) {
      expect(within(button).getByText(word)).toBeDefined();
    }
  },
);

test.each([
  ["somebody in no organization", OWN, [OWN], true],
  ["an account with organizations off", ACME, [OWN, ACME], false],
  ["somebody whose organizations haven't loaded", null, [], true],
])("the button is the picture alone for %s", async (_, active, orgs, isOn) => {
  process.env.NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS = String(isOn);
  inPlaces(active, orgs, orgs.length > 0);
  const button = await menuButton();

  expect(button.getAttribute("aria-label")).toBe("Open profile menu");
  expect(button.textContent).toBe("");
});

const GLOBEX_ROW = "GGlobex invited youAs an admin · until Fri, Jan 8";
const BRIGHTBOOKS_ROW =
  "BBrightbooks invited youAs a member · until Sun, Jan 10";

test("invitations stand first under Switch to, the one that ends soonest on top, and open their sheet on Home", async () => {
  iAmInvited(BRIGHTBOOKS, GLOBEX);
  inPlaces(ACME, [OWN, ACME]);
  await openMenu();

  const list = screen.getByRole("group", { name: "Switch to" });
  const invitations = await within(list).findAllByTestId("invitation-row");
  expect(words(invitations)).toEqual([GLOBEX_ROW, BRIGHTBOOKS_ROW]);
  expect(invitations[0].getAttribute("href")).toBe(
    "/home?invitation=inv-globex",
  );
  const [firstPlace] = within(list).getAllByRole("button");
  expect(
    invitations[1].compareDocumentPosition(firstPlace) &
      Node.DOCUMENT_POSITION_FOLLOWING,
  ).toBeTruthy();

  await userEvent.click(invitations[0]);
  await waitFor(() =>
    expect(screen.queryByTestId("account-menu-popover")).toBeNull(),
  );
});

test("somebody on their own finds the invitation above their card", async () => {
  iAmInvited(BRIGHTBOOKS);
  inPlaces(OWN, [OWN]);
  await openMenu();

  const invitation = await screen.findByTestId("invitation-row");
  expect(words([invitation])).toEqual([BRIGHTBOOKS_ROW]);
  expect(
    invitation.compareDocumentPosition(card()) &
      Node.DOCUMENT_POSITION_FOLLOWING,
  ).toBeTruthy();
  expect(screen.queryByText("Switch to")).toBeNull();
});

test("on a phone the menu has the invitation of somebody on their own, who has no chip", async () => {
  iAmInvited(BRIGHTBOOKS);
  mayCreate(false);
  inPlaces(OWN, [OWN]);
  await openMenu({ isPhone: true });

  expect(words([await screen.findByTestId("invitation-row")])).toEqual([
    BRIGHTBOOKS_ROW,
  ]);
  await waitFor(() => expect(queryClient.isFetching()).toBe(0));
  expect(screen.queryByTestId("start-organization-row")).toBeNull();
});

// A menu longer than the screen would put "Log out" out of reach.
test.each([
  ["on a phone, for somebody on their own", OWN, [OWN], true],
  ["on a computer, in an organization", ACME, [OWN, ACME], false],
])("the menu scrolls when it is long, %s", async (_, active, orgs, isPhone) => {
  inPlaces(active, orgs);
  const menu = await openMenu({ isPhone });

  expect([...menu.classList]).toEqual(
    expect.arrayContaining([
      "max-h-[var(--radix-popover-content-available-height)]",
      "overflow-y-auto",
    ]),
  );
});

test("on a phone with a chip, the menu leaves the invitation and the dot to it", async () => {
  iAmInvited(BRIGHTBOOKS);
  inPlaces(ACME, [OWN, ACME]);
  const menu = await openMenu({ isPhone: true });

  await within(menu).findByRole("link", { name: "Your settings" });
  await waitFor(() => expect(queryClient.isFetching()).toBe(0));
  expect(screen.queryByTestId("invitation-row")).toBeNull();
  expect(
    screen.queryByRole("button", { name: /An invitation is waiting\.$/ }),
  ).toBeNull();
});

test.each([
  ["somebody in an organization", ACME, [OWN, ACME]],
  ["somebody on their own", OWN, [OWN]],
])(
  "the button says that an invitation waits, for %s",
  async (_, active, orgs) => {
    iAmInvited(BRIGHTBOOKS);
    inPlaces(active, orgs);
    await menuButton();

    expect(
      await screen.findByRole("button", {
        name: /An invitation is waiting\.$/,
      }),
    ).toBeDefined();
  },
);

test("on a phone the dot comes with the invitation's row, once the places have loaded", async () => {
  iAmInvited(BRIGHTBOOKS);
  useOrgTeamStore.setState({ activeOrgID: null, orgs: [], isLoaded: false });
  await openMenu({ isPhone: true });
  await waitFor(() => expect(queryClient.isFetching()).toBe(0));
  const dot = { name: /An invitation is waiting\.$/ };
  expect(screen.queryByTestId("invitation-row")).toBeNull();
  expect(screen.queryByRole("button", dot)).toBeNull();

  act(() => inPlaces(OWN, [OWN]));

  expect(await screen.findByTestId("invitation-row")).toBeDefined();
  expect(await screen.findByRole("button", dot)).toBeDefined();
});

test("on a phone in an open chat, which has no chip, the menu has the invitation and its dot", async () => {
  Object.assign(page, { pathname: "/home", search: "sessionId=chat-1" });
  iAmInvited(BRIGHTBOOKS);
  inPlaces(ACME, [OWN, ACME]);
  await openMenu({ isPhone: true });

  expect(await screen.findByTestId("invitation-row")).toBeDefined();
  expect(
    screen.getByRole("button", { name: /An invitation is waiting\.$/ }),
  ).toBeDefined();
});

test("invitations that couldn't be read leave the button and the menu as they are", async () => {
  let asked = 0;
  server.use(
    http.get("*/api/invitations/pending", () => {
      asked += 1;
      return HttpResponse.json({ detail: "error" }, { status: 500 });
    }),
  );
  inPlaces(ACME, [OWN, ACME]);
  await openMenu();

  await waitFor(() => expect(asked).toBeGreaterThan(0));
  await waitFor(() => expect(queryClient.isFetching()).toBe(0));
  expect(screen.queryByTestId("invitation-row")).toBeNull();
  expect(
    screen.queryByRole("button", { name: /An invitation is waiting\.$/ }),
  ).toBeNull();
});

test("organizations that start alike have different letters on the button", async () => {
  const labs = { ...ACME, id: "org-labs", name: "Acme Labs" };
  inPlaces(ACME, [OWN, ACME, labs]);
  const button = await menuButton();
  expect(within(button).getByText("AC")).toBeDefined();

  act(() => inPlaces(labs, [OWN, ACME, labs]));
  expect(within(button).getByText("AL")).toBeDefined();
  expect(within(button).queryByText("AC")).toBeNull();
});

test("the button has the organization's name alone while the person's is missing", async () => {
  server.use(
    http.get("*/api/store/profile", () =>
      HttpResponse.json({ username: "", name: "", avatar_url: "" }),
    ),
  );
  inPlaces(ACME, [OWN, ACME]);
  const button = await menuButton();

  expect(button.getAttribute("aria-label")).toBe("Open profile menu: Acme");
  const name = within(button).getByText("Acme");
  expect(name.parentElement?.children).toHaveLength(1);
});

test("the button says that a team plan waits", async () => {
  mayCreate(true, true);
  inPlaces(ACME, [OWN, ACME]);
  await menuButton();

  expect(
    await screen.findByRole("button", { name: /Your team plan is ready\.$/ }),
  ).toBeDefined();
});
