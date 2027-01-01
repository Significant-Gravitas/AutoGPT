import { getV1GetUserCredits } from "@/app/api/__generated__/endpoints/credits/credits";
import {
  getGetV2GetPersonalOrganizationContextQueryKey,
  type getV2GetPersonalOrganizationContextResponse,
} from "@/app/api/__generated__/endpoints/orgs/orgs";
import { Providers } from "@/app/providers";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import { getQueryClient } from "@/lib/react-query/queryClient";
import { server } from "@/mocks/mock-server";
import { useOrgTeamStore } from "@/services/org-team/store";
import { Key, storage } from "@/services/storage/local-storage";
import { useQuery } from "@tanstack/react-query";
import { act, cleanup, render, screen, waitFor } from "@testing-library/react";
import { http, HttpResponse } from "msw";
import type { ReactNode } from "react";
import {
  afterEach,
  beforeEach,
  describe,
  expect,
  it,
  onTestFinished,
  vi,
} from "vitest";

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

// A team organization saved by a member who switched to it on dev, where
// organizations are on. Here they are off, so it must never be used. The one
// request that names it asks whether they are still in it.
const SAVED_ORG = "old-shared-org";
const SAVED_TEAM = "old-shared-team";
const PERSONAL_ORG = "personal-1";
const DEFAULT_TEAM = "team-1";

interface Sent {
  path: string;
  probe: string | null;
  org: string | null;
  team: string | null;
}

const sent: Sent[] = [];

function record({ request }: { request: Request }) {
  sent.push({
    path: new URL(request.url).pathname,
    probe: request.headers.get("X-Probe"),
    org: request.headers.get("X-Org-Id"),
    team: request.headers.get("X-Team-Id"),
  });
}

// The page sends one request as it mounts, before the workspace has loaded,
// and another once it has.
function Page() {
  const isLoaded = useOrgTeamStore((state) => state.isLoaded);
  useQuery({
    queryKey: ["probe", "at-mount"],
    queryFn: () => getV1GetUserCredits({ headers: { "X-Probe": "at-mount" } }),
  });
  useQuery({
    queryKey: ["probe", "once-loaded"],
    queryFn: () =>
      getV1GetUserCredits({ headers: { "X-Probe": "once-loaded" } }),
    enabled: isLoaded,
  });
  return <span>Page content</span>;
}

function renderApp() {
  render(
    <Providers>
      <Page />
    </Providers>,
  );
}

function flagsAnswer(answer: "off" | "none") {
  return http.get("*/api/feature-flags", () =>
    // Not configured: every flag has its default, organizations off. A vendor
    // that is configured but leaves the flag out has not answered yet.
    HttpResponse.json({ flags: {}, configured: answer === "none" }),
  );
}

const ASKS_ABOUT_IT = `/api/proxy/api/orgs/${SAVED_ORG}`;

function carryingTheSavedScope() {
  return sent.filter(
    (request) =>
      request.path !== ASKS_ABOUT_IT &&
      (request.org === SAVED_ORG || request.team === SAVED_TEAM),
  );
}

function probes(name: string) {
  return sent.filter((request) => request.probe === name);
}

beforeEach(() => {
  sent.length = 0;
  server.events.on("request:start", record);
  vi.stubEnv("NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS", "");
  vi.stubEnv("NEXT_PUBLIC_PW_TEST", "false");
  storage.set(Key.ACTIVE_ORG, SAVED_ORG);
  storage.set(Key.ACTIVE_TEAM, SAVED_TEAM);
  useAuthStore.setState({
    user: {
      id: "owner-1",
      email: "owner@example.com",
      role: "authenticated",
      user_metadata: {},
    },
    isUserLoading: false,
    hasLoadedUser: true,
  });
  // A page load: the store starts empty, as the module does.
  useOrgTeamStore.setState({
    activeOrgID: null,
    activeTeamID: null,
    orgs: [],
    teams: [],
    isLoaded: false,
    switchCount: 0,
  });
  server.use(
    http.get("*/api/integrations/providers", () => HttpResponse.json([])),
    http.get("*/api/integrations/providers/system", () =>
      HttpResponse.json([]),
    ),
    http.get("*/api/integrations/credentials", () => HttpResponse.json([])),
    http.get("*/api/credits", () => HttpResponse.json({ credits: 100 })),
    http.get(`*/api/orgs/${SAVED_ORG}`, () =>
      HttpResponse.json(
        { detail: "Organization collaboration is not enabled" },
        { status: 403 },
      ),
    ),
    flagsAnswer("off"),
    // The personal workspace in one answer: the org and its default team.
    http.get("*/api/orgs/default", () =>
      HttpResponse.json({
        id: PERSONAL_ORG,
        name: "Personal",
        slug: "personal",
        is_personal: true,
        avatar_url: null,
        member_count: 1,
        default_team: {
          id: DEFAULT_TEAM,
          org_id: PERSONAL_ORG,
          is_default: true,
          is_member: true,
          name: "Default",
          slug: "default",
          join_policy: "OPEN",
        },
      }),
    ),
  );
});

afterEach(() => {
  server.events.removeListener("request:start", record);
  cleanup();
  getQueryClient().clear();
  vi.unstubAllEnvs();
  vi.useRealTimers();
  vi.restoreAllMocks();
  window.localStorage.clear();
});

describe("a saved team organization, with organizations off", () => {
  it("never reaches a request: the page renders at once, then works in the personal workspace", async () => {
    const resetQueries = vi.spyOn(getQueryClient(), "resetQueries");

    renderApp();
    // Before any lookup has answered.
    expect(screen.getByText("Page content")).toBeDefined();
    expect(useOrgTeamStore.getState().activeOrgID).toBeNull();

    await waitFor(() => expect(probes("once-loaded")).toHaveLength(1));

    expect(carryingTheSavedScope()).toEqual([]);
    // Sent before the workspace loaded: no organization, so the server answers
    // from the personal workspace.
    expect(probes("at-mount")).toEqual([
      expect.objectContaining({ org: null, team: null }),
    ]);
    expect(probes("once-loaded")).toEqual([
      expect.objectContaining({ org: PERSONAL_ORG, team: DEFAULT_TEAM }),
    ]);
    expect(useOrgTeamStore.getState()).toMatchObject({
      activeOrgID: PERSONAL_ORG,
      activeTeamID: DEFAULT_TEAM,
      isLoaded: true,
      switchCount: 0,
    });
    expect(storage.get(Key.ACTIVE_ORG)).toBeNull();
    expect(storage.get(Key.ACTIVE_TEAM)).toBeNull();
    // What loaded before the workspace was already the personal workspace's:
    // nothing is fetched again.
    expect(resetQueries).not.toHaveBeenCalled();
    // The workspace opened from the personal organization's one answer.
    await waitFor(() =>
      expect(
        sent
          .map((request) => request.path)
          .filter((path) => path.startsWith("/api/proxy/api/orgs")),
      ).toEqual(["/api/proxy/api/orgs/default", ASKS_ABOUT_IT]),
    );
    expect(screen.getByText("Page content")).toBeDefined();
  });

  it("leaves the personal organization's answer for the screens that read more of it, as old as its request", async () => {
    vi.useFakeTimers({ toFake: ["Date"], now: 1_000_000 });
    let answer = () => {};
    const isAnswered = new Promise<void>((resolve) => (answer = resolve));
    onTestFinished(() => answer());
    server.use(
      // Without an answer of its own, the one above gives it.
      http.get("*/api/orgs/default", async () => void (await isAnswered)),
    );
    renderApp();
    await waitFor(() =>
      expect(sent.map(({ path }) => path)).toContain(
        "/api/proxy/api/orgs/default",
      ),
    );

    vi.setSystemTime(1_005_000);
    answer();
    await waitFor(() => expect(useOrgTeamStore.getState().isLoaded).toBe(true));

    const state =
      getQueryClient().getQueryState<getV2GetPersonalOrganizationContextResponse>(
        getGetV2GetPersonalOrganizationContextQueryKey(),
      );
    expect(state?.data).toMatchObject({
      status: 200,
      data: { id: PERSONAL_ORG },
    });
    expect(state?.dataUpdatedAt).toBe(1_000_000);
  });

  it("asks for the personal organization while the flag is still unanswered, and opens nothing until it answers", async () => {
    server.use(flagsAnswer("none"));

    renderApp();
    expect(screen.getByText("Page content")).toBeDefined();

    await waitFor(() => {
      expect(probes("at-mount")).toHaveLength(1);
      expect(sent.map((request) => request.path)).toContain(
        "/api/proxy/api/orgs/default",
      );
    });

    expect(carryingTheSavedScope()).toEqual([]);
    expect(useOrgTeamStore.getState()).toMatchObject({
      activeOrgID: null,
      isLoaded: false,
    });
    expect(probes("once-loaded")).toEqual([]);
    // Unanswered is not off: the choice stays for the answer.
    expect(storage.get(Key.ACTIVE_ORG)).toBe(SAVED_ORG);
    expect(screen.getByText("Page content")).toBeDefined();
  });

  it("opens the personal workspace when the flag times out, and keeps the saved choice for a later answer", async () => {
    vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout"] });
    server.use(flagsAnswer("none"));

    await act(async () => {
      renderApp();
      await vi.advanceTimersByTimeAsync(0);
    });
    expect(screen.getByText("Page content")).toBeDefined();
    expect(useOrgTeamStore.getState().isLoaded).toBe(false);

    await act(() => vi.advanceTimersByTimeAsync(5_000));
    await act(() =>
      vi.waitFor(() => expect(probes("once-loaded")).toHaveLength(1)),
    );

    expect(carryingTheSavedScope()).toEqual([]);
    expect(probes("once-loaded")).toEqual([
      expect.objectContaining({ org: PERSONAL_ORG, team: DEFAULT_TEAM }),
    ]);
    expect(storage.get(Key.ACTIVE_ORG)).toBe(SAVED_ORG);
    expect(storage.get(Key.ACTIVE_TEAM)).toBe(SAVED_TEAM);
  });

  it("shows the retry, never the saved organization, when the personal lookup fails", async () => {
    server.use(
      http.get("*/api/orgs/default", () =>
        HttpResponse.json({ detail: "unavailable" }, { status: 503 }),
      ),
    );

    renderApp();
    expect(screen.getByText("Page content")).toBeDefined();

    await screen.findByText("We couldn't load your workspace.");
    expect(screen.queryByText("Page content")).toBeNull();
    expect(carryingTheSavedScope()).toEqual([]);
    expect(probes("at-mount")).toEqual([
      expect.objectContaining({ org: null, team: null }),
    ]);
    expect(useOrgTeamStore.getState().activeOrgID).toBeNull();
    expect(storage.get(Key.ACTIVE_ORG)).toBeNull();
  });
});
