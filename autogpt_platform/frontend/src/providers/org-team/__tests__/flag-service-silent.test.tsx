import AllTeamsPage from "@/app/(platform)/teams/page";
import {
  DESIGN,
  GENERAL,
  ORG_ID,
  ORG_NAME,
  SECRET,
} from "@/app/(platform)/teams/__tests__/fixtures";
import { getV1GetUserCredits } from "@/app/api/__generated__/endpoints/credits/credits";
import { Providers } from "@/app/providers";
import { setLastUsedTeam } from "@/components/contextual/TeamPicker/helpers";
import { TeamPicker } from "@/components/contextual/TeamPicker/TeamPicker";
import { useCreateTeamSelection } from "@/components/contextual/TeamPicker/useCreateTeamSelection";
import { AccountMenu } from "@/components/layout/Navbar/components/AccountMenu/AccountMenu";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import { getQueryClient } from "@/lib/react-query/queryClient";
import { server } from "@/mocks/mock-server";
import { areOrganizationsOff } from "@/services/org-team/scoped-queries";
import { useOrgTeamStore } from "@/services/org-team/store";
import { Key, storage } from "@/services/storage/local-storage";
import {
  act,
  cleanup,
  fireEvent,
  render,
  screen,
  within,
} from "@testing-library/react";
import { http, HttpResponse } from "msw";
import { Component, type ReactNode } from "react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";

// The flag service goes quiet while someone works in a team: the server
// answers, but leaves organizations out. Every screen keeps the last answer.

vi.mock("@/providers/onboarding/onboarding-provider", () => ({
  default: ({ children }: { children: ReactNode }) => children,
}));
vi.mock("@/providers/posthog/posthog-provider", () => ({
  PostHogProvider: ({ children }: { children: ReactNode }) => children,
  PostHogPageViewTracker: () => null,
  PostHogUserTracker: () => null,
}));
vi.mock("@/components/monitor/SentryUserTracker", () => ({
  SentryUserTracker: () => null,
}));
vi.mock("@/services/analytics/AdsConversionTracker", () => ({
  AdsConversionTracker: () => null,
}));
vi.mock("@/services/analytics/AttributionReporter", () => ({
  AttributionReporter: () => null,
}));
vi.mock("@/lib/auth/hooks/useAuth", () => ({
  useAuth: () => {
    const { user, isUserLoading } = useAuthStore();
    return { user, isUserLoading, isLoggedIn: Boolean(user) };
  },
}));
vi.mock("next-themes", () => ({
  ThemeProvider: ({ children }: { children: ReactNode }) => children,
}));
vi.mock("nuqs/adapters/next/app", () => ({
  NuqsAdapter: ({ children }: { children: ReactNode }) => children,
}));

// Past the app's 5 s wait for the flag service.
const LATE_MS = 6_000;
// The longest the app goes before it asks again.
const ASK_AGAIN_MS = 60_000;

const PRIVATE_TEAM = { ...SECRET, is_member: true };
const COMPANY = {
  id: ORG_ID,
  name: ORG_NAME,
  slug: "acme",
  is_personal: false,
  avatar_url: null,
  description: null,
  member_count: 4,
  created_at: "2026-01-01T00:00:00Z",
};

let flags: Record<string, unknown>;
let created: { org: string | null; team: string | null }[];

function personalOf(userID: string | undefined) {
  return {
    ...COMPANY,
    id: `personal-${userID}`,
    name: "Personal",
    slug: `personal-${userID}`,
    is_personal: true,
  };
}

function Composer() {
  const { teamId, setTeamId, hasTeams, teamsFailed, teamRequestInit } =
    useCreateTeamSelection();
  return (
    <>
      <TeamPicker
        hasTeams={hasTeams}
        teamsFailed={teamsFailed}
        value={teamId}
        onChange={setTeamId}
      />
      <button onClick={() => void getV1GetUserCredits(teamRequestInit)}>
        Create here
      </button>
    </>
  );
}

// Next's notFound() page, for the team pages.
class NotFoundBoundary extends Component<{ children: ReactNode }> {
  state = { isNotFound: false };
  static getDerivedStateFromError() {
    return { isNotFound: true };
  }
  render() {
    return this.state.isNotFound ? "Page not found" : this.props.children;
  }
}

function signIn(id: string) {
  useAuthStore.setState({
    user: {
      id,
      email: `${id}@example.com`,
      role: "authenticated",
      user_metadata: {},
    },
    isUserLoading: false,
    hasLoadedUser: true,
  });
}

async function pass(ms: number) {
  await act(() => vi.advanceTimersByTimeAsync(ms));
}

async function until(check: () => void) {
  await act(() => vi.waitFor(check, { timeout: 5_000 }));
}

async function answerFlags(next: Record<string, unknown>) {
  flags = next;
  void getQueryClient().invalidateQueries({ queryKey: ["/api/feature-flags"] });
  await pass(LATE_MS);
}

async function openInTeam() {
  await act(async () => {
    render(
      <Providers>
        <AccountMenu userName="Sam" menuItemGroups={[]} />
        <Composer />
        <NotFoundBoundary>
          <AllTeamsPage />
        </NotFoundBoundary>
      </Providers>,
    );
    await vi.advanceTimersByTimeAsync(0);
  });
  await until(() => {
    expect(picker()?.textContent).toContain(PRIVATE_TEAM.name);
    expect(screen.getByRole("region", { name: "Your teams" })).toBeDefined();
  });
  await pass(LATE_MS);
}

// The menu's list of organizations, opening the menu if it is closed.
async function switchList() {
  if (!screen.queryByTestId("account-menu-popover")) {
    fireEvent.click(screen.getByRole("button", { name: /^Open profile menu/ }));
    await pass(0);
  }
  expect(screen.getByTestId("account-menu-popover")).toBeDefined();
  return screen.queryByRole("group", { name: "Switch to" });
}

async function expectPlainMenu() {
  expect(await switchList()).toBeNull();
  expect(screen.queryByTestId("account-menu-place")).toBeNull();
  expect(screen.queryByTestId("create-organization-button")).toBeNull();
}

function picker() {
  return screen.queryByRole("combobox", { name: "Team" });
}

async function create() {
  created = [];
  fireEvent.click(screen.getByText("Create here"));
  await until(() => expect(created).toHaveLength(1));
  return created[0];
}

beforeEach(() => {
  vi.useFakeTimers({
    toFake: ["setTimeout", "clearTimeout", "setInterval", "clearInterval"],
  });
  vi.stubEnv("NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS", "");
  vi.stubEnv("NEXT_PUBLIC_PW_TEST", "false");
  vi.spyOn(console, "error").mockImplementation(() => undefined);
  flags = { SHOW_ORG_SETTINGS: true };
  created = [];
  window.localStorage.clear();
  storage.set(Key.ACTIVE_ORG, ORG_ID);
  setLastUsedTeam(ORG_ID, PRIVATE_TEAM.id);
  signIn("sam");
  useOrgTeamStore.setState(useOrgTeamStore.getInitialState());
  server.use(
    http.get("*/api/feature-flags", () =>
      HttpResponse.json({ flags, configured: true }),
    ),
    http.get("*/api/orgs", () =>
      HttpResponse.json([
        personalOf(useAuthStore.getState().user?.id),
        COMPANY,
      ]),
    ),
    http.get("*/api/orgs/default", () => {
      const personal = personalOf(useAuthStore.getState().user?.id);
      return HttpResponse.json({
        ...personal,
        default_team: {
          ...GENERAL,
          id: "own-general",
          org_id: personal.id,
          is_member: true,
        },
      });
    }),
    http.get("*/api/orgs/:orgID/workspaces", () =>
      HttpResponse.json([GENERAL, DESIGN, PRIVATE_TEAM]),
    ),
    http.get("*/api/credits", ({ request }) => {
      created.push({
        org: request.headers.get("X-Org-Id"),
        team: request.headers.get("X-Team-Id"),
      });
      return HttpResponse.json({ credits: 1 });
    }),
    http.get("*/api/integrations/providers", () => HttpResponse.json([])),
    http.get("*/api/integrations/providers/system", () =>
      HttpResponse.json([]),
    ),
    http.get("*/api/integrations/credentials", () => HttpResponse.json([])),
  );
});

afterEach(async () => {
  await pass(LATE_MS);
  cleanup();
  getQueryClient().clear();
  vi.useRealTimers();
  vi.unstubAllEnvs();
  vi.restoreAllMocks();
  window.localStorage.clear();
});

it("keeps new work in the private team picked, and the picker on screen", async () => {
  await openInTeam();
  expect(await create()).toEqual({ org: ORG_ID, team: PRIVATE_TEAM.id });

  await answerFlags({});

  expect(await create()).toEqual({ org: ORG_ID, team: PRIVATE_TEAM.id });
  expect(picker()?.textContent).toContain(PRIVATE_TEAM.name);
});

it("keeps the team pages and the organization switcher", async () => {
  await openInTeam();

  await answerFlags({});

  expect(screen.queryByText("Page not found")).toBeNull();
  expect(screen.getByRole("region", { name: "Your teams" })).toBeDefined();
  const list = await switchList();
  expect(areOrganizationsOff()).toBe(false);

  // A place in it can still be picked.
  await until(() =>
    expect(
      within(list!).getByRole("button", { name: /just you$/ }),
    ).toBeDefined(),
  );
  fireEvent.click(within(list!).getByRole("button", { name: /just you$/ }));
  await until(() =>
    expect(useOrgTeamStore.getState()).toMatchObject({
      activeOrgID: "personal-sam",
      isLoaded: true,
    }),
  );
});

it("closes everything as soon as the service says off, without a reload", async () => {
  await openInTeam();
  await answerFlags({});

  // Nothing prompts this one: the app is still asking on its own.
  flags = { SHOW_ORG_SETTINGS: false };
  await pass(ASK_AGAIN_MS);

  await until(() =>
    expect(useOrgTeamStore.getState()).toMatchObject({
      activeOrgID: "personal-sam",
      isLoaded: true,
    }),
  );
  expect(areOrganizationsOff()).toBe(true);
  expect(picker()).toBeNull();
  expect(screen.getByText("Page not found")).toBeDefined();
  await expectPlainMenu();
  expect(await create()).toEqual({ org: "personal-sam", team: "own-general" });
});

it.each([
  { how: "another account signs in after a sign-out", next: "alex", out: true },
  { how: "the same account signs back in", next: "sam", out: true },
  { how: "another account takes over the tab", next: "alex", out: false },
])("never carries the answer over when $how", async ({ next, out }) => {
  await openInTeam();
  flags = {};

  if (out) {
    act(() => useAuthStore.setState({ user: null, hasLoadedUser: false }));
    await pass(0);
  }
  act(() => signIn(next));
  await pass(LATE_MS);

  expect(picker()).toBeNull();
  await expectPlainMenu();
  const personalID = `personal-${next}`;
  await until(() =>
    expect(useOrgTeamStore.getState().activeOrgID).toBe(personalID),
  );
  expect((await create()).org).toBe(personalID);
});
