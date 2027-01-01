import {
  getGetV2GetOrganizationPlanMockHandler,
  getGetV2GetOrganizationPlanStatusMockHandler,
  getGetV2GetPersonalOrganizationContextMockHandler,
  getGetV2GetPersonalOrganizationContextResponseMock,
  getGetV2ListOrganizationMembersMockHandler,
} from "@/app/api/__generated__/endpoints/orgs/orgs.msw";
import { getGetV2ListPendingInvitationsForCurrentUserMockHandler } from "@/app/api/__generated__/endpoints/invitations/invitations.msw";
import { getGetPlatformConfigMockHandler } from "@/app/api/__generated__/endpoints/platform-config/platform-config.msw";
import type { OrgMemberResponse } from "@/app/api/__generated__/models/orgMemberResponse";
import type { OrgPlanResponse } from "@/app/api/__generated__/models/orgPlanResponse";
import type { OrgPlanStatus } from "@/app/api/__generated__/models/orgPlanStatus";
import { HOME_SCROLLER } from "@/app/(platform)/copilot/helpers/floatingControlsBand";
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
import {
  afterEach,
  beforeEach,
  expect,
  onTestFinished,
  test,
  vi,
} from "vitest";
import { InsetHeaderTitle } from "../components/InsetHeaderTitle/InsetHeaderTitle";
import { PlaceChip } from "../components/PlaceChip/PlaceChip";

const page = vi.hoisted(() => ({ pathname: "/library", search: "" }));
vi.mock("next/navigation", async (importOriginal) => ({
  ...(await importOriginal<typeof import("next/navigation")>()),
  usePathname: () => page.pathname,
  useSearchParams: () => new URLSearchParams(page.search),
  useRouter: () => ({ push: vi.fn(), replace: vi.fn(), prefetch: vi.fn() }),
}));

const ACME: Org = {
  id: "org-acme",
  name: "Acme",
  slug: "acme",
  avatarUrl: null,
  isPersonal: false,
  memberCount: 12,
};
const NORTHWIND: Org = { ...ACME, id: "org-n", name: "Northwind" };
const OWN: Org = {
  ...ACME,
  id: "org-own",
  name: "sam's organization",
  isPersonal: true,
  memberCount: 1,
};
const ME = "user-sam";

function openPage(
  path: string,
  { active = ACME, orgs = [OWN, ACME, NORTHWIND] } = {},
) {
  const [pathname, search = ""] = path.split("?");
  Object.assign(page, { pathname, search });
  useOrgTeamStore.setState({
    activeOrgID: active.id,
    personalOrgID: OWN.id,
    orgs,
    isLoaded: true,
  });
  return render(
    <>
      <InsetHeaderTitle />
      <PlaceChip />
    </>,
  );
}

function iAm(role: Partial<OrgMemberResponse>) {
  server.use(
    getGetV2ListOrganizationMembersMockHandler([
      {
        id: "m-1",
        user_id: ME,
        email: "sam@acme.com",
        name: "Sam Okafor",
        is_owner: false,
        is_admin: false,
        is_billing_manager: false,
        is_you: true,
        joined_at: new Date("2026-03-03T10:00:00Z"),
        ...role,
      },
    ]),
  );
}

function planIs(
  plan: Partial<OrgPlanResponse>,
  status: Partial<OrgPlanStatus> = {},
) {
  const org = { org_id: ACME.id, owner_name: null, can_renew: true };
  const dates = { ends_at: null, full_access_until: null };
  server.use(
    getGetV2GetOrganizationPlanMockHandler({
      ...org,
      ...dates,
      state: "active",
      tier: "BUSINESS",
      seats: 15,
      seats_in_use: 14,
      ...plan,
    }),
    getGetV2GetOrganizationPlanStatusMockHandler({
      ...org,
      ...dates,
      org_name: ACME.name,
      state: "none",
      ...status,
    }),
  );
}

function addHomeScroller() {
  const scroller = document.createElement("div");
  scroller.dataset.slot = HOME_SCROLLER;
  document.body.append(scroller);
  onTestFinished(() => scroller.remove());
  return scroller;
}

async function openSheet(name = "Acme") {
  await userEvent.click(screen.getByTestId("place-chip"));
  return screen.findByRole("dialog", { name });
}

function linksIn(sheet: HTMLElement) {
  return within(sheet)
    .getAllByRole("link")
    .map((link) => [link.textContent, link.getAttribute("href")]);
}

beforeEach(() => {
  vi.stubEnv("NEXT_PUBLIC_BEHAVE_AS", "CLOUD");
  process.env.NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS = "true";
  window.innerWidth = 390;
  useAuthStore.setState({
    user: { id: ME, email: "sam@acme.com" } as never,
    hasLoadedUser: true,
    isUserLoading: false,
  });
  server.use(
    getGetPlatformConfigMockHandler({ payment_enabled: true }),
    getGetV2ListPendingInvitationsForCurrentUserMockHandler([]),
    getGetV2GetPersonalOrganizationContextMockHandler(
      getGetV2GetPersonalOrganizationContextResponseMock({
        can_create_organization: true,
        team_plan_ready: false,
      }),
    ),
    http.get("*/api/store/profile", () =>
      HttpResponse.json({
        username: "sam-okafor",
        name: "Sam Okafor",
        avatar_url: "",
      }),
    ),
  );
  iAm({ is_owner: true });
  planIs({});
});

afterEach(() => {
  vi.unstubAllEnvs();
  delete process.env.NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS;
  window.innerWidth = 1024;
  useAuthStore.setState({ user: null });
  useOrgTeamStore.setState({ activeOrgID: null, orgs: [], isLoaded: false });
  window.localStorage.clear();
});

test.each([
  ["/library", "Workflows in"],
  ["/artifacts", "Files in"],
  ["/experts", "Experts in"],
  ["/teams", "All teams in"],
])("%s says which organization it shows", (path, words) => {
  openPage(path);

  expect(screen.getByText(words)).toBeDefined();
  expect(screen.getByRole("button", { name: /Acme$/ })).toBeDefined();
});

test.each([
  "/home",
  "/marketplace",
  "/build",
  "/teams/team-1",
  "/experts/expert",
])("%s has the chip alone", (path) => {
  openPage(path);

  expect(screen.getByRole("button", { name: /Acme$/ })).toBeDefined();
  expect(screen.queryByText(/ in$/)).toBeNull();
});

test("an open chat has no chip", () => {
  openPage("/home?sessionId=chat-1");

  expect(screen.queryByTestId("place-chip")).toBeNull();
});

test("someone in no organization has no chip, and Files keeps its own title", () => {
  openPage("/artifacts", { active: OWN, orgs: [OWN] });

  expect(screen.queryByTestId("place-chip")).toBeNull();
  expect(screen.queryByText("Files in")).toBeNull();
  expect(screen.getByText("Files").parentElement?.className).not.toContain(
    "max-md:hidden",
  );
});

test("with organizations off there is no chip", () => {
  process.env.NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS = "false";
  openPage("/library");

  expect(screen.queryByTestId("place-chip")).toBeNull();
});

test("the chip goes as Home scrolls down, and comes back at its top", () => {
  openPage("/home");
  const scroller = addHomeScroller();

  scroller.scrollTop = 200;
  fireEvent.scroll(scroller);
  expect(screen.queryByTestId("place-chip")).toBeNull();

  scroller.scrollTop = 0;
  fireEvent.scroll(scroller);
  expect(screen.getByTestId("place-chip")).toBeDefined();
});

const SETTINGS = ["Acme settings", "/settings/organization?tab=members"];
const INVITE = ["Invite people", "/settings/organization?tab=members&invite=1"];
const BILLING = ["Billing", "/settings/billing"];

test.each([
  { role: { is_owner: true }, says: "you own it", links: [SETTINGS, INVITE] },
  {
    role: { is_admin: true },
    says: "you're an admin",
    links: [SETTINGS, INVITE],
  },
  {
    role: { is_billing_manager: true },
    says: "you're a billing manager",
    links: [SETTINGS, BILLING],
  },
  { role: {}, says: "you're a member", links: [SETTINGS] },
])("its sheet says '$says'", async ({ role, says, links }) => {
  iAm(role);
  openPage("/library");
  const sheet = await openSheet();

  expect(
    await within(sheet).findByText(`Team plan · 12 members · ${says}`),
  ).toBeDefined();
  expect(linksIn(sheet)).toEqual(links);
});

test("the sheet says when the plan is about to end", async () => {
  planIs({}, { state: "ending", ends_at: new Date("2027-01-01T00:00:00Z") });
  openPage("/library");
  const sheet = await openSheet();

  expect(
    await within(sheet).findByText(
      "Team plan, last day Thu, Dec 31 · 12 members",
    ),
  ).toBeDefined();
});

test("without a plan the sheet says so, and inviting is off", async () => {
  planIs({ state: "none", tier: null, seats: null, seats_in_use: null });
  openPage("/library");
  const sheet = await openSheet();

  expect(
    await within(sheet).findByText("No plan yet · 12 members · you own it"),
  ).toBeDefined();
  expect(within(sheet).getByText("Needs a plan")).toBeDefined();
  expect(linksIn(sheet)).toEqual([SETTINGS]);
});

test("picking a place in the sheet opens it", async () => {
  openPage("/library");
  const sheet = await openSheet();
  await userEvent.click(
    within(sheet).getByRole("button", { name: /^Northwind/ }),
  );

  expect(useOrgTeamStore.getState().activeOrgID).toBe(NORTHWIND.id);
  await waitFor(() =>
    expect(screen.queryByRole("dialog", { name: "Acme" })).toBeNull(),
  );
});

test("in your own place the chip and its sheet say Personal", async () => {
  openPage("/library", { active: OWN });
  expect(screen.getByRole("button", { name: /Personal$/ })).toBeDefined();
  const sheet = await openSheet("Personal");

  expect(within(sheet).getByText("Just you")).toBeDefined();
  expect(within(sheet).queryByRole("link")).toBeNull();
  expect(within(sheet).getByRole("button", { name: /^Acme/ })).toBeDefined();
});

test("in your own place All teams has the chip alone: it has none", () => {
  openPage("/teams", { active: OWN });
  expect(screen.getByRole("button", { name: /Personal$/ })).toBeDefined();
  expect(screen.queryByText("All teams in")).toBeNull();
});

test("a personal organization goes by its own name until it is known whose it is, and the sheet asks", async () => {
  const theirs = { ...OWN, id: "org-theirs", name: "Priya's organization" };
  openPage("/library", { active: OWN, orgs: [theirs, OWN, ACME] });
  act(() => useOrgTeamStore.setState({ personalOrgID: null }));
  const sheet = await openSheet(OWN.name);

  expect(within(sheet).queryByText("Just you")).toBeNull();
  expect(within(sheet).queryByRole("link")).toBeNull();
  expect(useOrgTeamStore.getState().missesPersonalOrg).toBe(true);
});

test("a waiting invitation puts a dot on the chip and comes first in its sheet", async () => {
  server.use(
    getGetV2ListPendingInvitationsForCurrentUserMockHandler([
      {
        id: "inv-brightbooks",
        org_id: "org-brightbooks",
        org_name: "Brightbooks",
        org_slug: "brightbooks",
        is_admin: false,
        is_billing_manager: true,
        expires_at: new Date("2026-12-28T12:00:00Z"),
        created_at: new Date("2026-12-21T12:00:00Z"),
      },
    ]),
  );
  openPage("/library");
  expect(
    await screen.findByRole("button", {
      name: "Acme. An invitation is waiting.",
    }),
  ).toBeDefined();
  const sheet = await openSheet();

  const [first] = within(
    within(sheet).getByRole("group", { name: "Switch to" }),
  ).getAllByRole("link");
  expect(first.textContent).toContain("Brightbooks invited you");
  expect(first.textContent).toContain("As a billing manager");
  await userEvent.click(first);
  expect(screen.getByTestId("place-chip").getAttribute("aria-expanded")).toBe(
    "false",
  );
});

test("somebody in two personal organizations isn't taken to be on their own, and the server is asked which is theirs", () => {
  const theirs = { ...OWN, id: "org-theirs", name: "Priya's organization" };
  openPage("/library", { active: theirs, orgs: [theirs, OWN] });
  act(() => useOrgTeamStore.setState({ personalOrgID: null }));

  expect(
    screen.getByRole("button", { name: /Priya's organization$/ }),
  ).toBeDefined();
  expect(useOrgTeamStore.getState().missesPersonalOrg).toBe(true);

  act(() => useOrgTeamStore.getState().setPersonalOrgID(theirs.id));
  expect(screen.getByRole("button", { name: /Personal$/ })).toBeDefined();
});

test("the chip isn't there on a Home that is already scrolled when the organizations load", () => {
  const scroller = addHomeScroller();
  scroller.scrollTop = 200;
  openPage("/home");

  expect(screen.queryByTestId("place-chip")).toBeNull();
});
