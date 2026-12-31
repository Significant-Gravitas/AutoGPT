import { ComputerPanelContent } from "@/app/(platform)/copilot/components/ArtifactPanel/components/ComputerPanelContent";
import { SESSION_LIST_REFETCH_INTERVAL_MS } from "@/app/(platform)/copilot/useSessionList";
import { getGetV2GetPersonalOrganizationContextQueryKey } from "@/app/api/__generated__/endpoints/orgs/orgs";
import { Providers } from "@/app/providers";
import { RecentChats } from "@/components/layout/AppSidebar/components/RecentChats/RecentChats";
import {
  groupedRead,
  type SidebarChat,
} from "@/components/layout/AppSidebar/components/RecentChats/__tests__/sidebarBackend";
import { SwitchToList } from "@/components/layout/Navbar/components/OrganizationSwitcher/components/SwitchToList";
import { Toaster } from "@/components/molecules/Toast/toaster";
import { toast } from "@/components/molecules/Toast/use-toast";
import { SidebarProvider } from "@/components/molecules/Sidebar/Sidebar";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import type { User } from "@/lib/auth/types";
import { getQueryClient } from "@/lib/react-query/queryClient";
import { server } from "@/mocks/mock-server";
import {
  ORG_HEADER_NAME,
  TEAM_HEADER_NAME,
} from "@/services/org-team/header-names";
import { startPendingOpen } from "@/services/org-team/pending-open";
import { useOrgTeamStore } from "@/services/org-team/store";
import { usePlanScope } from "@/services/org-team/usePlanScope";
import { Key, storage } from "@/services/storage/local-storage";
import {
  act,
  cleanup,
  fireEvent,
  render,
  renderHook,
  screen,
  waitFor,
} from "@testing-library/react";
import { http, HttpResponse } from "msw";
import type { ReactNode } from "react";
import { toast as sonner } from "sonner";
import {
  afterEach,
  beforeEach,
  describe,
  expect,
  it,
  onTestFinished,
  vi,
} from "vitest";

const router = vi.hoisted(() => ({
  push: vi.fn(),
  replace: vi.fn(),
  prefetch: vi.fn(),
  refresh: vi.fn(),
}));
vi.mock("next/navigation", async (importOriginal) => ({
  ...(await importOriginal<typeof import("next/navigation")>()),
  useRouter: () => router,
  usePathname: () => "/library",
  useSearchParams: () => new URLSearchParams(),
  useParams: () => ({}),
}));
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
vi.mock("nuqs/adapters/next/app", async () => {
  const { NuqsTestingAdapter } = await import("nuqs/adapters/testing");
  return { NuqsAdapter: NuqsTestingAdapter };
});

const MEMBER: User = {
  id: "member-1",
  email: "member@example.com",
  role: "authenticated",
  user_metadata: {},
};
const PERSONAL_ORG = {
  id: "personal-1",
  name: "Personal",
  slug: "personal",
  is_personal: true,
  avatar_url: null,
  member_count: 1,
};
const TEAM_ORG = {
  ...PERSONAL_ORG,
  id: "acme",
  name: "Acme",
  slug: "acme",
  is_personal: false,
  member_count: 4,
};
// Another person's personal organization, which a member's list can hold
// too, ahead of their own.
const SOMEONE_ELSES_ORG = {
  ...PERSONAL_ORG,
  id: "personal-of-someone-else",
  name: "Someone Else",
  slug: "someone-else",
};
// The member's personal organization as an earlier session's lookup named
// it, before they converted that one into a team organization, say.
const EARLIER_PERSONAL_ORG = {
  ...PERSONAL_ORG,
  id: "personal-before-conversion",
  slug: "personal-before",
};
// What the server answers in an organization the caller can no longer act in
// (`get_request_context`).
const NOT_A_MEMBER = "User is not an active member of this organization";
const DELETED = "This organization has been deleted";
// What it answers a request naming a team of the organization the caller is
// no longer an active member of (`get_request_context`).
const NOT_IN_THE_TEAM = "User is not an active member of this workspace";
const SQUAD_ID = `${TEAM_ORG.id}-squad`;
// What it answers a request in the open organization about work in another
// one (a route acting on a chat it found by id checks the chat's): words
// naming that one, never the two above, as the open one is still the member's.
const GLOBEX_CHAT = "globex-chat";
const NOT_A_MEMBER_THERE =
  "This is in Globex, where you're not an active member, so you can't use this feature.";
const DELETED_THERE =
  "This is in Globex, which has been deleted, so you can't use this feature.";

const CHATS: Record<string, SidebarChat[]> = {
  [TEAM_ORG.id]: [{ id: "acme-chat", title: "Acme launch plan" }],
  [PERSONAL_ORG.id]: [{ id: "own-chat", title: "My own notes" }],
  [SOMEONE_ELSES_ORG.id]: [{ id: "their-chat", title: "Their notes" }],
};

// React Query retries a failed read three times, 1, 2 and 4 seconds apart.
const RETRIES_MS = 7_000;

interface SentRequest {
  path: string;
  orgID: string | null;
  teamID: string | null;
  refused: boolean;
}

// Every request the app sent, in order, with the organization it named.
let sent: SentRequest[] = [];
// The organization the server refuses from now on, and why.
let refusal: { orgID: string; detail: string } | null = null;
// The organization lists a second team, Squad, the member is in.
let squadListed = false;
// The team the server refuses from now on: the member was taken out of it.
let refusedTeam: string | null = null;
// The member is removed as soon as the server has listed their organizations.
let removedAfterListing = false;
// Their list holds someone else's personal organization ahead of their own.
let someoneElsesListedFirst = false;
// Answers a test holds back. Each is released when the test ends, if not
// before, so a failing assertion leaves no request open.
let heldAnswers: (() => void)[] = [];
// Settles when the server may name the member's own personal organization
// (`GET /api/orgs/default`); a test can hold that answer back.
let personalNamed: Promise<void> = Promise.resolve();
// How many times the app has asked the server to name it, and the server's
// answer to each ask, which a test can change.
let personalLookups = 0;
let answerPersonalLookup: (nth: number) => Promise<Response> = namePersonalOrg;

function holdAnAnswer() {
  let release = () => {};
  const released = new Promise<void>((resolve) => {
    release = resolve;
  });
  heldAnswers.push(release);
  return { released, release };
}

async function namePersonalOrg() {
  await personalNamed;
  return HttpResponse.json(defaultOrgAnswer(PERSONAL_ORG));
}

function defaultOrgAnswer(org: typeof PERSONAL_ORG) {
  return { ...org, default_team: teamsOf(org.id)[0] };
}

function teamsOf(orgID: string) {
  const general = {
    id: `${orgID}-general`,
    org_id: orgID,
    is_default: true,
    is_member: true,
    name: "General",
    slug: "general",
    join_policy: "OPEN",
  };
  if (!squadListed || orgID !== TEAM_ORG.id) return [general];
  const squad = {
    ...general,
    id: SQUAD_ID,
    is_default: false,
    is_member: refusedTeam !== SQUAD_ID,
    name: "Squad",
    slug: "squad",
  };
  return [general, squad];
}

function serveTheMember() {
  server.use(
    // As the server checks every request: one naming a refused organization
    // is refused, whatever it asks for.
    http.all("*/api/*", ({ request }) => {
      const orgID = request.headers.get(ORG_HEADER_NAME);
      const teamID = request.headers.get(TEAM_HEADER_NAME);
      const refused = refusal !== null && orgID === refusal.orgID;
      const teamRefused = refusedTeam !== null && teamID === refusedTeam;
      sent.push({
        path: new URL(request.url).pathname,
        orgID,
        teamID,
        refused: refused || teamRefused,
      });
      if (refusal && refused) {
        return HttpResponse.json({ detail: refusal.detail }, { status: 403 });
      }
      if (teamRefused) {
        return HttpResponse.json({ detail: NOT_IN_THE_TEAM }, { status: 403 });
      }
    }),
    http.get("*/api/feature-flags", () =>
      HttpResponse.json({
        flags: { SHOW_ORG_SETTINGS: true },
        configured: false,
      }),
    ),
    http.get("*/api/orgs/default", () => {
      personalLookups += 1;
      return answerPersonalLookup(personalLookups);
    }),
    http.get("*/api/orgs", () => {
      const personal = someoneElsesListedFirst
        ? [SOMEONE_ELSES_ORG, PERSONAL_ORG]
        : [PERSONAL_ORG];
      const listed = refusal ? personal : [...personal, TEAM_ORG];
      if (removedAfterListing) {
        refusal = { orgID: TEAM_ORG.id, detail: NOT_A_MEMBER };
      }
      return HttpResponse.json(listed);
    }),
    http.get("*/api/orgs/:orgID/workspaces", ({ params }) =>
      HttpResponse.json(teamsOf(String(params.orgID))),
    ),
    http.get("*/api/chat/session-groups", ({ request }) => {
      const orgID = request.headers.get(ORG_HEADER_NAME) ?? PERSONAL_ORG.id;
      const params = new URL(request.url).searchParams;
      return HttpResponse.json(groupedRead(CHATS[orgID] ?? [], params));
    }),
    http.get("*/api/integrations/providers", () => HttpResponse.json([])),
    http.get("*/api/integrations/providers/system", () =>
      HttpResponse.json([]),
    ),
    http.get("*/api/integrations/credentials", () => HttpResponse.json([])),
  );
}

interface OpenOptions {
  // The account menu's organization list, there while someone is signed in.
  withAccountMenu?: boolean;
  // More of the app, beside the sidebar.
  also?: ReactNode;
}

function openTheApp({ withAccountMenu = false, also }: OpenOptions = {}) {
  // A page load: the session is still being checked. (A tab that knows it is
  // signed out clears the saved organization.)
  useAuthStore.setState({ isUserLoading: true });
  render(
    <Providers>
      <SidebarProvider>
        <RecentChats />
      </SidebarProvider>
      {withAccountMenu ? <AccountMenuWhileSignedIn /> : null}
      {also}
    </Providers>,
  );
  act(() => {
    useAuthStore.setState({
      user: MEMBER,
      isUserLoading: false,
      hasLoadedUser: true,
    });
  });
}

// Signing back in opens it afresh, on whatever answer it has cached.
function AccountMenuWhileSignedIn() {
  const user = useAuthStore((state) => state.user);
  return user ? (
    <SwitchToList person={{}} onSwitch={() => {}} onStart={() => {}} />
  ) : null;
}

async function passTime(ms: number) {
  await act(async () => {
    vi.advanceTimersByTime(ms);
  });
  // What the timers sent is answered, and React commits it.
  await act(async () => {
    await new Promise((resolve) => setTimeout(resolve, 50));
  });
}

function namingTheTeamOrg(requests: SentRequest[]) {
  return requests.filter((request) => request.orgID === TEAM_ORG.id);
}

function afterTheFirstRefusal() {
  return sent.slice(sent.findIndex((request) => request.refused) + 1);
}

// Returns what lets the server answer.
function holdBackThePersonalOrg() {
  const held = holdAnAnswer();
  personalNamed = held.released;
  return held.release;
}

// The member signs out on this tab, then back in: no reload in between.
function signOutAndBackIn() {
  act(() => {
    useAuthStore.setState({
      user: null,
      isUserLoading: false,
      hasLoadedUser: false,
    });
  });
  expect(useOrgTeamStore.getState().personalOrgID).toBeNull();
  // They open the team organization again.
  storage.set(Key.ACTIVE_ORG, TEAM_ORG.id);
  act(() => {
    useAuthStore.setState({
      user: MEMBER,
      isUserLoading: false,
      hasLoadedUser: true,
    });
  });
}

async function loseTheTeamOrg() {
  refusal = { orgID: TEAM_ORG.id, detail: NOT_A_MEMBER };
  await passTime(SESSION_LIST_REFETCH_INTERVAL_MS);
}

beforeEach(() => {
  vi.useFakeTimers({ shouldAdvanceTime: true });
  vi.stubEnv("NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS", "");
  vi.stubEnv("NEXT_PUBLIC_PW_TEST", "false");
  sent = [];
  refusal = null;
  squadListed = false;
  refusedTeam = null;
  removedAfterListing = false;
  someoneElsesListedFirst = false;
  personalNamed = Promise.resolve();
  personalLookups = 0;
  answerPersonalLookup = namePersonalOrg;
  useAuthStore.setState({
    user: null,
    isUserLoading: false,
    hasLoadedUser: false,
  });
  useOrgTeamStore.setState({
    activeOrgID: null,
    activeTeamID: null,
    orgs: [],
    teams: [],
    isLoaded: false,
    switchCount: 0,
    personalOrgID: null,
    awaitingPersonalOrg: false,
  });
  // The member had the team organization open when they last used the app.
  storage.set(Key.ACTIVE_ORG, TEAM_ORG.id);
  serveTheMember();
  router.replace.mockClear();
});

afterEach(() => {
  for (const release of heldAnswers) release();
  heldAnswers = [];
  cleanup();
  getQueryClient().clear();
  vi.unstubAllEnvs();
  vi.useRealTimers();
  window.localStorage.clear();
});

describe("a team the server stops letting the member use", () => {
  it("when they're taken out of the open team, its first refused read opens the organization's home, which stays open, and nothing asks in the team again", async () => {
    squadListed = true;
    openTheApp();
    expect(await screen.findByText("Acme launch plan")).toBeDefined();
    await waitFor(() =>
      expect(useOrgTeamStore.getState().teams.map((team) => team.id)).toContain(
        SQUAD_ID,
      ),
    );
    // They open Squad, and the chat list is read there.
    act(() => useOrgTeamStore.getState().setActiveTeam(SQUAD_ID));
    await passTime(SESSION_LIST_REFETCH_INTERVAL_MS);
    await waitFor(() =>
      expect(sent.some((request) => request.teamID === SQUAD_ID)).toBe(true),
    );

    refusedTeam = SQUAD_ID;
    await passTime(SESSION_LIST_REFETCH_INTERVAL_MS);

    await waitFor(() =>
      expect(useOrgTeamStore.getState().activeTeamID).toBeNull(),
    );
    // Past every retry the refused read had, and the next poll.
    await passTime(RETRIES_MS + SESSION_LIST_REFETCH_INTERVAL_MS);
    const firstRefusal = sent.findIndex((request) => request.refused);
    expect(sent[firstRefusal]).toMatchObject({
      path: "/api/proxy/api/chat/session-groups",
      orgID: TEAM_ORG.id,
      teamID: SQUAD_ID,
    });
    expect(
      sent
        .slice(firstRefusal + 1)
        .filter((request) => request.teamID === SQUAD_ID),
    ).toEqual([]);
    expect(useOrgTeamStore.getState().activeOrgID).toBe(TEAM_ORG.id);
    expect(
      useOrgTeamStore.getState().teams.map((team) => team.id),
    ).not.toContain(SQUAD_ID);
    expect(screen.getByText("Acme launch plan")).toBeDefined();
  });
});

describe("an organization the server stops letting the member use", () => {
  it.each([
    {
      why: "the member is removed from it",
      detail: NOT_A_MEMBER,
      says: "You were removed. You're back in your personal account.",
    },
    {
      why: "it is deleted",
      detail: DELETED,
      says: "This organization has been deleted. You're back in your personal account.",
    },
  ])(
    "when $why while it is open, its first refused read takes the app to the personal organization's Home and says why, and nothing asks in it again",
    async ({ detail, says }) => {
      openTheApp({ also: <Toaster /> });
      expect(await screen.findByText("Acme launch plan")).toBeDefined();

      refusal = { orgID: TEAM_ORG.id, detail };
      await passTime(SESSION_LIST_REFETCH_INTERVAL_MS);

      expect(await screen.findByText("My own notes")).toBeDefined();
      expect(screen.queryByText("Acme launch plan")).toBeNull();
      expect(
        await screen.findByText(`You're no longer in ${TEAM_ORG.name}`),
      ).toBeDefined();
      expect(screen.getByText(says)).toBeDefined();
      expect(router.replace).toHaveBeenCalledWith("/home");
      // Past every retry the refused read had, and the next poll.
      await passTime(RETRIES_MS + SESSION_LIST_REFETCH_INTERVAL_MS);

      const firstRefusal = sent.findIndex((request) => request.refused);
      expect(sent[firstRefusal]?.path).toBe(
        "/api/proxy/api/chat/session-groups",
      );
      expect(namingTheTeamOrg(sent.slice(firstRefusal + 1))).toEqual([]);
      expect(useOrgTeamStore.getState().activeOrgID).toBe(PERSONAL_ORG.id);
      // A reload opens the personal organization too.
      expect(storage.get(Key.ACTIVE_ORG)).toBe(PERSONAL_ORG.id);
    },
  );

  describe("a link pressed just before", () => {
    // Its page opens in place of Home, as Next writes it to the URL.
    function openPage(path: string) {
      window.history.pushState({}, "", path);
      return passTime(200);
    }

    beforeEach(async () => {
      const href = window.location.href;
      onTestFinished(() => window.history.replaceState(null, "", href));
      openTheApp();
      expect(await screen.findByText("Acme launch plan")).toBeDefined();
      await loseTheTeamOrg();
      await waitFor(() => expect(router.replace).toHaveBeenCalledTimes(1));
    });

    it("doesn't keep the person from Home", async () => {
      await openPage("/artifacts");
      expect(router.replace.mock.calls).toEqual([["/home"], ["/home"]]);

      // That page writes a filter to the URL, which cancels the way Home.
      window.history.replaceState({}, "", "/artifacts?kind=image");
      await passTime(200);
      expect(router.replace).toHaveBeenCalledTimes(3);

      await openPage("/home");
      await openPage("/library");
      expect(router.replace).toHaveBeenCalledTimes(3);
    });

    it("gives way to an organization opened since, on a page of its own", async () => {
      // An invitation accepted just before, whose "See {team}" goes on now.
      startPendingOpen();
      await openPage("/teams/design");

      expect(router.replace).toHaveBeenCalledTimes(1);
    });

    it("ends with the session, whose login page stays", async () => {
      act(() => useAuthStore.setState({ user: null }));
      await openPage("/login");

      expect(router.replace).toHaveBeenCalledTimes(1);
    });

    it("is told from one pressed since, which is followed", async () => {
      fireEvent.click(document.body);
      await openPage("/library");

      expect(router.replace).toHaveBeenCalledTimes(1);
    });
  });

  // The page's requests go out beside the team list, not after it, so several
  // can be refused at once: each is asked once, and none is asked there again.
  it("when it is refused as it opens, the personal organization opens instead, and nothing asks in it again", async () => {
    removedAfterListing = true;

    openTheApp();

    expect(await screen.findByText("My own notes")).toBeDefined();
    await passTime(RETRIES_MS + SESSION_LIST_REFETCH_INTERVAL_MS);
    const asked = namingTheTeamOrg(sent);
    expect(asked.map((request) => request.path)).toContain(
      "/api/proxy/api/orgs/acme/workspaces",
    );
    expect(asked.every((request) => request.refused)).toBe(true);
    expect(new Set(asked.map((request) => request.path)).size).toBe(
      asked.length,
    );
    expect(screen.queryByText("Acme launch plan")).toBeNull();
    expect(useOrgTeamStore.getState().activeOrgID).toBe(PERSONAL_ORG.id);
  });

  it("gives way to the member's own personal organization, as the server names it, though someone else's comes first in their list", async () => {
    someoneElsesListedFirst = true;
    openTheApp();
    expect(await screen.findByText("Acme launch plan")).toBeDefined();

    refusal = { orgID: TEAM_ORG.id, detail: NOT_A_MEMBER };
    await passTime(SESSION_LIST_REFETCH_INTERVAL_MS);

    expect(await screen.findByText("My own notes")).toBeDefined();
    await passTime(RETRIES_MS + SESSION_LIST_REFETCH_INTERVAL_MS);
    expect(screen.queryByText("Their notes")).toBeNull();
    expect(
      sent.filter((request) => request.orgID === SOMEONE_ELSES_ORG.id),
    ).toEqual([]);
    expect(useOrgTeamStore.getState().activeOrgID).toBe(PERSONAL_ORG.id);
    expect(storage.get(Key.ACTIVE_ORG)).toBe(PERSONAL_ORG.id);
  });

  it("on a device that never asked for the member's own personal organization, asks once the open one is lost, with none open until the server names it", async () => {
    // Organizations on before the first render, and the saved organization
    // listed: the device opens it without asking for the personal one.
    vi.stubEnv("NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS", "true");
    someoneElsesListedFirst = true;
    const namePersonal = holdBackThePersonalOrg();
    openTheApp();
    expect(await screen.findByText("Acme launch plan")).toBeDefined();
    expect(sent.map((request) => request.path)).not.toContain(
      "/api/proxy/api/orgs/default",
    );

    refusal = { orgID: TEAM_ORG.id, detail: NOT_A_MEMBER };
    await passTime(SESSION_LIST_REFETCH_INTERVAL_MS);

    // Asked with no organization, the server answers from the member's own.
    expect(await screen.findByText("My own notes")).toBeDefined();
    await waitFor(() =>
      expect(afterTheFirstRefusal().map((request) => request.path)).toContain(
        "/api/proxy/api/orgs/default",
      ),
    );
    await passTime(RETRIES_MS + SESSION_LIST_REFETCH_INTERVAL_MS);
    expect(useOrgTeamStore.getState().activeOrgID).toBeNull();
    expect(
      afterTheFirstRefusal().filter((request) => request.orgID !== null),
    ).toEqual([]);

    await act(async () => namePersonal());

    await waitFor(() =>
      expect(useOrgTeamStore.getState().activeOrgID).toBe(PERSONAL_ORG.id),
    );
    expect(storage.get(Key.ACTIVE_ORG)).toBe(PERSONAL_ORG.id);
    await waitFor(() =>
      expect(afterTheFirstRefusal().map((request) => request.orgID)).toContain(
        PERSONAL_ORG.id,
      ),
    );
    await passTime(SESSION_LIST_REFETCH_INTERVAL_MS);
    expect(
      afterTheFirstRefusal().filter(
        (request) =>
          request.orgID === TEAM_ORG.id ||
          request.orgID === SOMEONE_ELSES_ORG.id,
      ),
    ).toEqual([]);
  });

  it("after the member signs out and back in on the same tab, losing the organization still takes them to their own personal one", async () => {
    openTheApp();
    expect(await screen.findByText("Acme launch plan")).toBeDefined();
    await waitFor(() =>
      expect(useOrgTeamStore.getState().personalOrgID).toBe(PERSONAL_ORG.id),
    );

    signOutAndBackIn();
    expect(await screen.findByText("Acme launch plan")).toBeDefined();
    await loseTheTeamOrg();

    await waitFor(() =>
      expect(useOrgTeamStore.getState().activeOrgID).toBe(PERSONAL_ORG.id),
    );
    expect(useOrgTeamStore.getState().awaitingPersonalOrg).toBe(false);
    expect(await screen.findByText("My own notes")).toBeDefined();
  });

  it("never records an answer still out from an earlier session, even the same member's", async () => {
    // The start-up's ask is answered only after the member signed out and
    // back in, naming the personal organization they had back then.
    const firstAsk = holdAnAnswer();
    answerPersonalLookup = async (nth) => {
      if (nth > 1) return HttpResponse.json(defaultOrgAnswer(PERSONAL_ORG));
      await firstAsk.released;
      return HttpResponse.json(defaultOrgAnswer(EARLIER_PERSONAL_ORG));
    };
    openTheApp();
    expect(await screen.findByText("Acme launch plan")).toBeDefined();
    await waitFor(() => expect(personalLookups).toBe(1));

    signOutAndBackIn();
    expect(await screen.findByText("Acme launch plan")).toBeDefined();
    await loseTheTeamOrg();
    await waitFor(() =>
      expect(useOrgTeamStore.getState().activeOrgID).toBe(PERSONAL_ORG.id),
    );

    await act(async () => firstAsk.release());
    await passTime(SESSION_LIST_REFETCH_INTERVAL_MS);

    expect(useOrgTeamStore.getState()).toMatchObject({
      personalOrgID: PERSONAL_ORG.id,
      activeOrgID: PERSONAL_ORG.id,
    });
    expect(storage.get(Key.ACTIVE_ORG)).toBe(PERSONAL_ORG.id);
  });

  it("when the personal organization's lookup failed earlier, a lost organization asks once more instead of waiting until a reload", async () => {
    answerPersonalLookup = async (nth) =>
      nth > 1
        ? HttpResponse.json(defaultOrgAnswer(PERSONAL_ORG))
        : HttpResponse.json({ detail: "unavailable" }, { status: 503 });
    openTheApp();
    expect(await screen.findByText("Acme launch plan")).toBeDefined();
    await waitFor(() => expect(personalLookups).toBe(1));

    await loseTheTeamOrg();

    await waitFor(() =>
      expect(useOrgTeamStore.getState().activeOrgID).toBe(PERSONAL_ORG.id),
    );
    expect(personalLookups).toBe(2);
    expect(await screen.findByText("My own notes")).toBeDefined();
  });

  it("when the personal organization can't be looked up at all, stops waiting, so Billing can offer a retry that opens one", async () => {
    let isDown = true;
    answerPersonalLookup = async () =>
      isDown
        ? HttpResponse.json({ detail: "unavailable" }, { status: 503 })
        : HttpResponse.json(defaultOrgAnswer(PERSONAL_ORG));
    openTheApp();
    expect(await screen.findByText("Acme launch plan")).toBeDefined();
    await waitFor(() => expect(personalLookups).toBe(1));

    await loseTheTeamOrg();

    const scope = renderHook(() => usePlanScope());
    await waitFor(() => expect(scope.result.current).toBe("unknown"));
    expect(personalLookups).toBe(2);

    isDown = false;
    act(() => useOrgTeamStore.getState().retryLookup());

    await waitFor(() => expect(scope.result.current).toBe("personal"));
    expect(useOrgTeamStore.getState().activeOrgID).toBe(PERSONAL_ORG.id);
  });

  it("is asked for again when a page that misses it retries", async () => {
    vi.stubEnv("NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS", "true");
    let isDown = true;
    answerPersonalLookup = async () =>
      isDown
        ? HttpResponse.json({ detail: "unavailable" }, { status: 503 })
        : HttpResponse.json(defaultOrgAnswer(PERSONAL_ORG));
    openTheApp();
    expect(await screen.findByText("Acme launch plan")).toBeDefined();
    act(() => useOrgTeamStore.getState().missPersonalOrg());
    await waitFor(() =>
      expect(useOrgTeamStore.getState().personalOrgFailed).toBe(true),
    );

    isDown = false;
    act(() => useOrgTeamStore.getState().retryLookup());

    await waitFor(() =>
      expect(useOrgTeamStore.getState().personalOrgID).toBe(PERSONAL_ORG.id),
    );
    expect(useOrgTeamStore.getState().personalOrgFailed).toBe(false);
  });

  it("doesn't ask again for a member who signed out while the lookup a lost organization waited on was still out", async () => {
    const firstAsk = holdAnAnswer();
    answerPersonalLookup = async (nth) => {
      if (nth > 1) return HttpResponse.json(defaultOrgAnswer(PERSONAL_ORG));
      await firstAsk.released;
      return HttpResponse.json({ detail: "unavailable" }, { status: 503 });
    };
    openTheApp();
    expect(await screen.findByText("Acme launch plan")).toBeDefined();
    await loseTheTeamOrg();
    await waitFor(() =>
      expect(useOrgTeamStore.getState().awaitingPersonalOrg).toBe(true),
    );

    act(() => {
      useAuthStore.setState({
        user: null,
        isUserLoading: false,
        hasLoadedUser: false,
      });
    });
    await act(async () => firstAsk.release());
    await passTime(SESSION_LIST_REFETCH_INTERVAL_MS);

    expect(personalLookups).toBe(1);
    expect(useOrgTeamStore.getState().personalOrgID).toBeNull();
  });

  it("doesn't ask again when the lookup a lost organization waits on refused the account itself", async () => {
    // A banned account is signed out through /logout, not followed here.
    const leave = vi
      .spyOn(window.location, "replace")
      .mockImplementation(() => undefined);
    onTestFinished(() => leave.mockRestore());
    answerPersonalLookup = async () =>
      HttpResponse.json(
        {
          detail: {
            code: "account_banned",
            message: "This account has been banned.",
          },
        },
        { status: 403 },
      );
    openTheApp();
    expect(await screen.findByText("Acme launch plan")).toBeDefined();
    await waitFor(() => expect(personalLookups).toBe(1));

    await loseTheTeamOrg();
    await waitFor(() =>
      expect(useOrgTeamStore.getState().awaitingPersonalOrg).toBe(true),
    );
    await passTime(SESSION_LIST_REFETCH_INTERVAL_MS);

    expect(personalLookups).toBe(1);
  });

  it("never takes the personal organization from the account menu's answer, even one an earlier session left in its cache", async () => {
    // Organizations on before the first render, so the workspace never asks
    // for the personal organization on its own.
    vi.stubEnv("NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS", "true");
    openTheApp({ withAccountMenu: true });
    expect(await screen.findByText("Acme launch plan")).toBeDefined();

    act(() => {
      useAuthStore.setState({
        user: null,
        isUserLoading: false,
        hasLoadedUser: false,
      });
    });
    // The menu's answer from an earlier session of the same member, naming
    // the personal organization they had then (converted into a team
    // organization since). Signing out clears the query cache today; the
    // answer is put back as if it had stayed.
    getQueryClient().setQueryData(
      getGetV2GetPersonalOrganizationContextQueryKey(),
      {
        status: 200,
        data: {
          ...defaultOrgAnswer(EARLIER_PERSONAL_ORG),
          can_create_organization: true,
        },
        headers: new Headers(),
      },
    );
    storage.set(Key.ACTIVE_ORG, TEAM_ORG.id);
    act(() => {
      useAuthStore.setState({
        user: MEMBER,
        isUserLoading: false,
        hasLoadedUser: true,
      });
    });

    // The menu is back, on that answer.
    expect(useOrgTeamStore.getState().personalOrgID).toBeNull();

    expect(await screen.findByText("Acme launch plan")).toBeDefined();
    await loseTheTeamOrg();

    await waitFor(() =>
      expect(useOrgTeamStore.getState().activeOrgID).toBe(PERSONAL_ORG.id),
    );
    expect(useOrgTeamStore.getState().personalOrgID).toBe(PERSONAL_ORG.id);
    expect(
      sent.filter((request) => request.orgID === EARLIER_PERSONAL_ORG.id),
    ).toEqual([]);
  });
});

describe("a refusal about another organization's work", () => {
  // A chat of the member's in Globex, whose desktop they start with Acme open:
  // the server checks the chat's organization, not the open one.
  function serveTheGlobexChat(detail: string) {
    server.use(
      http.get("*/api/chat/sessions/:sessionID/computer", () =>
        HttpResponse.json({
          owner_kind: "session",
          owner_id: GLOBEX_CHAT,
          e2b_active: true,
          box: null,
          screen_on: false,
        }),
      ),
      http.post("*/api/chat/sessions/:sessionID/desktop", ({ request }) => {
        sent.push({
          path: new URL(request.url).pathname,
          orgID: request.headers.get(ORG_HEADER_NAME),
          teamID: request.headers.get(TEAM_HEADER_NAME),
          refused: true,
        });
        return HttpResponse.json({ detail }, { status: 403 });
      }),
    );
  }

  it.each([
    {
      why: "the member isn't active there any more",
      detail: NOT_A_MEMBER_THERE,
    },
    { why: "it has been deleted", detail: DELETED_THERE },
  ])(
    "when $why, the app shows the refusal, which names it, and keeps the open organization",
    async ({ detail }) => {
      serveTheGlobexChat(detail);
      openTheApp({
        also: (
          <>
            <ComputerPanelContent sessionId={GLOBEX_CHAT} />
            <Toaster />
          </>
        ),
      });
      expect(await screen.findByText("Acme launch plan")).toBeDefined();

      fireEvent.click(
        await screen.findByRole("button", { name: "Turn on screen" }),
      );

      expect(await screen.findByText(detail)).toBeDefined();
      // Past every retry a lost organization's reads would have, and the
      // next poll.
      await passTime(RETRIES_MS + SESSION_LIST_REFETCH_INTERVAL_MS);

      const refusedAt = sent.findIndex((request) => request.refused);
      expect(sent[refusedAt]).toEqual({
        path: `/api/proxy/api/chat/sessions/${GLOBEX_CHAT}/desktop`,
        orgID: TEAM_ORG.id,
        teamID: null,
        refused: true,
      });
      expect(useOrgTeamStore.getState().activeOrgID).toBe(TEAM_ORG.id);
      expect(storage.get(Key.ACTIVE_ORG)).toBe(TEAM_ORG.id);
      expect(useOrgTeamStore.getState().orgs.map((org) => org.id)).toContain(
        TEAM_ORG.id,
      );
      expect(screen.getByText("Acme launch plan")).toBeDefined();
      expect(screen.queryByText("My own notes")).toBeNull();
      const readsSince = sent
        .slice(refusedAt + 1)
        .filter((request) => request.path.endsWith("/session-groups"));
      expect(readsSince).not.toEqual([]);
      expect(
        readsSince.filter((request) => request.orgID !== TEAM_ORG.id),
      ).toEqual([]);
    },
  );
});

describe("the message that somebody is no longer in an organization", () => {
  const LOST = "You're no longer in Acme";
  const A_LONG_WHILE_MS = 10 * 60_000;

  async function readTheMessage() {
    openTheApp({ also: <Toaster /> });
    expect(await screen.findByText("Acme launch plan")).toBeDefined();
    await loseTheTeamOrg();
    expect(await screen.findByText(LOST)).toBeDefined();
  }

  afterEach(() => void sonner.dismiss());

  it("stays however long nobody looks, until it is closed", async () => {
    await readTheMessage();
    await passTime(A_LONG_WHILE_MS);
    expect(screen.getByText(LOST)).toBeDefined();

    fireEvent.click(screen.getByRole("button", { name: "Close toast" }));
    await passTime(1_000);
    expect(screen.queryByText(LOST)).toBeNull();
  });

  it("gives way to the next message of where the person is, which goes by itself", async () => {
    await readTheMessage();
    act(
      () =>
        void toast({ title: "You're in Globex now", replaceKey: "place" }),
    );

    expect(await screen.findByText("You're in Globex now")).toBeDefined();
    expect(screen.queryByText(LOST)).toBeNull();
    await passTime(A_LONG_WHILE_MS);
    await passTime(1_000);
    expect(screen.queryByText("You're in Globex now")).toBeNull();
  });

  it("isn't left for whoever signs in next", async () => {
    await readTheMessage();
    act(() => useAuthStore.setState({ user: null }));
    await passTime(1_000);

    expect(screen.queryByText(LOST)).toBeNull();
  });
});
