import { getGetV2ListOrganizationMembersMockHandler } from "@/app/api/__generated__/endpoints/orgs/orgs.msw";
import type { OrgMemberResponse } from "@/app/api/__generated__/models/orgMemberResponse";
import { setLastUsedTeam } from "@/components/contextual/TeamPicker/helpers";
import { toast } from "@/components/molecules/Toast/use-toast";
import { Toaster } from "@/components/molecules/Toast/toaster";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import { getQueryClient } from "@/lib/react-query/queryClient";
import { server } from "@/mocks/mock-server";
import {
  type Org,
  type Team,
  useOrgTeamStore,
} from "@/services/org-team/store";
import { act, render, screen, waitFor } from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { toast as sonner } from "sonner";
import {
  afterEach,
  beforeEach,
  expect,
  onTestFinished,
  test,
  vi,
} from "vitest";
import { SwitchToList } from "../components/SwitchToList";
import { roleOf } from "../helpers";

// The real ones, watched.
vi.mock("../helpers", { spy: true });
vi.mock("@/components/molecules/Toast/use-toast", { spy: true });

const router = vi.hoisted(() => ({ push: vi.fn(), replace: vi.fn() }));
vi.mock("next/navigation", async (importOriginal) => ({
  ...(await importOriginal<typeof import("next/navigation")>()),
  useRouter: () => router,
  usePathname: () => "/library",
  useSearchParams: () => new URLSearchParams(),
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
const GENERAL: Team = {
  id: "team-general",
  name: "General",
  slug: "general",
  isDefault: true,
  joinPolicy: "OPEN",
  orgId: NORTHWIND.id,
};
const MARKETING: Team = {
  ...GENERAL,
  id: "team-marketing",
  name: "Marketing",
  slug: "marketing",
  isDefault: false,
};
const ME = "user-sam";

const MEMBER = {
  id: "m-1",
  user_id: ME,
  email: "sam@acme.com",
  name: "Sam Okafor",
  is_owner: false,
  is_admin: false,
  is_billing_manager: false,
  joined_at: new Date("2026-03-03T10:00:00Z"),
};

function iAm(role: Partial<OrgMemberResponse>) {
  server.use(
    getGetV2ListOrganizationMembersMockHandler([{ ...MEMBER, ...role }]),
  );
}

// Every message so far, shown or replaced since.
function titlesSaid() {
  return vi.mocked(toast).mock.calls.map(([{ title }]) => title);
}

async function switchFrom(path: string, name: RegExp) {
  window.history.replaceState(null, "", path);
  render(
    <>
      <SwitchToList person={{ name: "Sam Okafor" }} onSwitch={() => {}} />
      <Toaster />
    </>,
  );
  await userEvent.click(screen.getByRole("button", { name }));
}

// What the provider does once Home is there and the organization has loaded.
function arrive(teams = [GENERAL]) {
  act(() =>
    useOrgTeamStore.setState({ teams, isLoaded: true, leavingPath: null }),
  );
}

beforeEach(() => {
  process.env.NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS = "true";
  useAuthStore.setState({
    user: { id: ME, email: "sam@acme.com" } as never,
    hasLoadedUser: true,
    isUserLoading: false,
  });
  useOrgTeamStore.setState({
    activeOrgID: ACME.id,
    personalOrgID: OWN.id,
    orgs: [OWN, ACME, NORTHWIND],
    isLoaded: true,
  });
  iAm({});
});

afterEach(() => {
  delete process.env.NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS;
  sonner.dismiss();
  vi.clearAllMocks();
  useAuthStore.setState({ user: null });
  window.history.replaceState(null, "", "/");
  window.localStorage.clear();
});

test("a switch opens the organization's Home, says where you are, and offers the page you left", async () => {
  await switchFrom("/library", /^Northwind/);
  expect(router.replace).toHaveBeenCalledWith("/home");
  expect(screen.queryByText("You're in Northwind now")).toBeNull();
  arrive();

  expect(await screen.findByText("You're in Northwind now")).toBeDefined();
  expect(
    screen.getByText("You're a member here. New work belongs to Northwind."),
  ).toBeDefined();

  await userEvent.click(screen.getByRole("button", { name: "Open Workflows" }));
  expect(router.push).toHaveBeenCalledWith("/library");
  await waitFor(() =>
    expect(screen.queryByText("You're in Northwind now")).toBeNull(),
  );
});

test.each([
  ["/artifacts", "Open Files"],
  ["/experts", "Open Experts"],
  ["/teams", "Open All teams"],
])("from %s the message offers '%s'", async (path, label) => {
  await switchFrom(path, /^Northwind/);
  arrive();

  expect(await screen.findByRole("button", { name: label })).toBeDefined();
});

test.each(["/home", "/library/agents/one", "/teams/design"])(
  "a page only the last organization has isn't offered (%s)",
  async (path) => {
    await switchFrom(path, /^Northwind/);
    arrive();

    expect(await screen.findByText("You're in Northwind now")).toBeDefined();
    expect(screen.queryByRole("button", { name: /^Open / })).toBeNull();
  },
);

test("says what you are there by the role you have", async () => {
  iAm({ is_admin: true, is_billing_manager: true });
  await switchFrom("/home", /^Northwind/);
  arrive();

  expect(
    await screen.findByText(
      "You're an admin and billing manager here. New work belongs to Northwind.",
    ),
  ).toBeDefined();
});

test("names the team new work goes to there, when you last picked one", async () => {
  setLastUsedTeam(NORTHWIND.id, MARKETING.id);
  await switchFrom("/library", /^Northwind/);
  arrive([MARKETING]);

  expect(
    await screen.findByText(
      "You're a member here. New work belongs to Marketing.",
    ),
  ).toBeDefined();
});

test("names the organization once you have left that team", async () => {
  setLastUsedTeam(NORTHWIND.id, "team-gone");
  await switchFrom("/library", /^Northwind/);
  arrive([MARKETING]);

  expect(
    await screen.findByText(
      "You're a member here. New work belongs to Northwind.",
    ),
  ).toBeDefined();
});

test.each([
  ["with a team remembered", MARKETING.id],
  ["with none remembered", null],
])(
  "promises no place for new work when your teams couldn't be loaded, %s",
  async (_, teamID) => {
    if (teamID) setLastUsedTeam(NORTHWIND.id, teamID);
    await switchFrom("/library", /^Northwind/);
    arrive([]);

    expect(await screen.findByText("You're a member here.")).toBeDefined();
    expect(screen.queryByText(/New work belongs/)).toBeNull();
  },
);

test("says where you are though your teams never load", async () => {
  await switchFrom("/library", /^Northwind/);
  vi.useFakeTimers({ shouldAdvanceTime: true });
  onTestFinished(() => void vi.useRealTimers());
  // Home is there and the organization is open, and its teams are still out.
  act(() => useOrgTeamStore.setState({ isOrgOpen: true, leavingPath: null }));
  await act(() => vi.advanceTimersByTimeAsync(9_000));
  expect(screen.queryByText("You're in Northwind now")).toBeNull();

  await act(() => vi.advanceTimersByTimeAsync(2_000));

  expect(await screen.findByText("You're in Northwind now")).toBeDefined();
  expect(screen.getByText("You're a member here.")).toBeDefined();
});

test("still says where you are when your role can't be read", async () => {
  server.use(
    http.get("*/api/orgs/:id/members", () =>
      HttpResponse.json({ detail: "down" }, { status: 500 }),
    ),
  );
  await switchFrom("/library", /^Northwind/);
  arrive();

  expect(
    await screen.findByText("New work belongs to Northwind."),
  ).toBeDefined();
});

test("your own place says that only you see work there", async () => {
  await switchFrom("/library", /^Sam Okafor/);
  arrive();

  expect(
    await screen.findByText("You're in your personal account now"),
  ).toBeDefined();
  expect(screen.getByText("Only you see work here.")).toBeDefined();
  expect(screen.getByRole("button", { name: "Open Workflows" })).toBeDefined();
});

test("your own place has no All teams to offer", async () => {
  await switchFrom("/teams", /^Sam Okafor/);
  arrive();

  expect(
    await screen.findByText("You're in your personal account now"),
  ).toBeDefined();
  expect(screen.queryByRole("button", { name: /^Open / })).toBeNull();
});

// Counts the reads of an organization's members, which `release` answers.
function holdMembersOf(orgID: string) {
  let asked = 0;
  let release = () => {};
  const released = new Promise<void>((resolve) => (release = resolve));
  onTestFinished(() => release());
  server.use(
    http.get(`*/api/orgs/${orgID}/members`, async () => {
      asked += 1;
      await released;
      return HttpResponse.json([MEMBER]);
    }),
  );
  return { asked: () => asked, release: () => release() };
}

test("a switch overtaken before it arrived says nothing", async () => {
  const members = holdMembersOf(NORTHWIND.id);
  await switchFrom("/library", /^Northwind/);
  await userEvent.click(screen.getByRole("button", { name: /^Sam Okafor/ }));
  arrive();

  expect(
    await screen.findByText("You're in your personal account now"),
  ).toBeDefined();
  expect(members.asked()).toBe(0);
  expect(screen.queryByText("You're in Northwind now")).toBeNull();
});

test.each([
  ["", false],
  [", even once you are back there", true],
])(
  "a message that comes late doesn't replace a newer one%s",
  async (_, isBack) => {
    const members = holdMembersOf(NORTHWIND.id);
    await switchFrom("/library", /^Northwind/);
    arrive();
    await waitFor(() => expect(members.asked()).toBe(1));
    await userEvent.click(screen.getByRole("button", { name: /^Sam Okafor/ }));
    arrive();
    const newer = await screen.findByText(
      "You're in your personal account now",
    );
    if (isBack) {
      act(() => useOrgTeamStore.getState().setActiveOrg(NORTHWIND.id));
      arrive();
    }

    vi.mocked(roleOf).mockClear();
    members.release();
    // The late answer has been read; the message would come right after.
    await waitFor(() => expect(roleOf).toHaveBeenCalled());
    await act(() => new Promise((resolve) => setTimeout(resolve)));

    expect(titlesSaid()).toEqual(["You're in your personal account now"]);
    expect(newer.isConnected).toBe(true);
    expect(screen.queryByText("You're in Northwind now")).toBeNull();
  },
);

test("an organization lost while your role is read is not said to be open", async () => {
  const members = holdMembersOf(NORTHWIND.id);
  await switchFrom("/library", /^Northwind/);
  arrive();
  await waitFor(() => expect(members.asked()).toBe(1));
  act(() => useOrgTeamStore.getState().loseOrg(NORTHWIND.id));

  vi.mocked(roleOf).mockClear();
  members.release();
  await waitFor(() => expect(roleOf).toHaveBeenCalled());
  await act(() => new Promise((resolve) => setTimeout(resolve)));

  expect(titlesSaid()).toEqual([]);
});

test("there, back and there again before the flags are read is one switch, from the last page", async () => {
  let answerFlags = () => {};
  const flags = new Promise<void>((resolve) => (answerFlags = resolve));
  const refresh = vi
    .spyOn(getQueryClient(), "invalidateQueries")
    .mockReturnValue(flags);
  onTestFinished(() => refresh.mockRestore());
  const members = holdMembersOf(NORTHWIND.id);
  members.release();

  await switchFrom("/library", /^Northwind/);
  await userEvent.click(screen.getByRole("button", { name: /^Sam Okafor/ }));
  window.history.replaceState(null, "", "/artifacts");
  await userEvent.click(screen.getByRole("button", { name: /^Northwind/ }));
  arrive();
  answerFlags();

  expect(
    await screen.findByRole("button", { name: "Open Files" }),
  ).toBeDefined();
  // The first switch would have read the role too.
  expect(members.asked()).toBe(1);
});
