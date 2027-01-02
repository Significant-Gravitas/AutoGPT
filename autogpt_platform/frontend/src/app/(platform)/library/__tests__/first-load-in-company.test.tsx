import { PlatformChrome } from "@/app/(platform)/PlatformChrome/PlatformChrome";
import { Providers } from "@/app/providers";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import AutoGPTServerAPI from "@/lib/autogpt-server-api";
import { getQueryClient } from "@/lib/react-query/queryClient";
import { server } from "@/mocks/mock-server";
import { useOrgTeamStore } from "@/services/org-team/store";
import { TrialStatusSync } from "@/services/trials/TrialStatusSync";
import { Key, storage } from "@/services/storage/local-storage";
import { act, cleanup, render, screen, waitFor } from "@testing-library/react";
import { http, HttpResponse } from "msw";
import type { ReactNode } from "react";
import { afterEach, beforeEach, expect, it, onTestFinished, vi } from "vitest";
import LibraryPage from "../page";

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
vi.mock("nuqs/adapters/next/app", async () => ({
  NuqsAdapter: (await import("nuqs/adapters/testing")).NuqsTestingAdapter,
}));
vi.mock("next/navigation", async (importActual) => ({
  ...(await importActual<typeof import("next/navigation")>()),
  useRouter: () => ({ push: vi.fn(), replace: vi.fn(), prefetch: vi.fn() }),
  usePathname: () => "/library",
  useSearchParams: () => new URLSearchParams(),
}));

const OWN = organization("own-sam", "Sam's own", true);
const ACME = organization("acme", "Acme", false);
const PROXY = "/api/proxy/api";
// What a page asks for before its organization opens, and who it goes by.
const SAME_IN_ACME = [
  "/platform-config",
  "/orgs/default",
  "/invitations/pending",
  "/credits/subscription",
  "/credits/trial",
  "/onboarding",
];

interface Asked {
  path: string;
  org: string | null;
}
const asked: Asked[] = [];
const held: (() => void)[] = [];

function record({ request }: { request: Request }) {
  const { pathname } = new URL(request.url);
  if (!pathname.startsWith(PROXY)) return;
  asked.push({
    path: pathname.slice(PROXY.length),
    org: request.headers.get("X-Org-Id"),
  });
}

function timesAsked(path: string, among = asked) {
  return among.filter((request) => request.path === path).length;
}

function organization(id: string, name: string, isPersonal: boolean) {
  return {
    id,
    name,
    slug: id,
    is_personal: isPersonal,
    avatar_url: null,
    member_count: isPersonal ? 1 : 4,
  };
}

function generalOf(orgID: string) {
  return {
    id: `${orgID}-general`,
    org_id: orgID,
    is_default: true,
    is_member: true,
    name: "General",
    slug: "general",
    join_policy: "OPEN",
  };
}

function hold() {
  let letOut!: () => void;
  const isOut = new Promise<void>((resolve) => {
    letOut = resolve;
  });
  held.push(letOut);
  return { isOut, letOut };
}

beforeEach(() => {
  // Again here: by now whatever a failed test had left on its way has ended.
  getQueryClient().clear();
  asked.length = 0;
  server.events.on("request:start", record);
  vi.stubEnv("NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS", "true");
  vi.stubEnv("NEXT_PUBLIC_PW_TEST", "false");
  vi.stubEnv("NEXT_PUBLIC_BEHAVE_AS", "CLOUD");
  useAuthStore.setState({
    user: {
      id: "sam",
      email: "sam@example.com",
      role: "authenticated",
      created_at: "2026-01-01T00:00:00Z",
      user_metadata: {},
    },
    isUserLoading: false,
    hasLoadedUser: true,
  });
  useOrgTeamStore.setState(useOrgTeamStore.getInitialState());
  server.use(
    http.get("*/api/orgs/default", () =>
      HttpResponse.json({ ...OWN, default_team: generalOf(OWN.id) }),
    ),
    http.get("*/api/orgs/:orgID/workspaces", ({ params }) =>
      HttpResponse.json([generalOf(String(params.orgID))]),
    ),
    http.get("*/api/platform-config", () =>
      HttpResponse.json({ payment_enabled: true }),
    ),
    http.get("*/api/invitations/pending", () => HttpResponse.json([])),
    http.get("*/api/credits/trial", () =>
      HttpResponse.json({ eligible: false, active: false }),
    ),
    http.get("*/api/credits/subscription", () =>
      HttpResponse.json({ tier: "PRO" }),
    ),
    http.get("*/api/store/profile", () =>
      HttpResponse.json({ username: "sam", name: "Sam", links: [] }),
    ),
    http.get("*/api/onboarding/completed", () =>
      HttpResponse.json({ is_completed: true }),
    ),
    http.get("*/api/onboarding", () =>
      HttpResponse.json({
        userId: "sam",
        completedSteps: ["ONBOARDING_COMPLETE", "WORKFLOWS_MOVED_NOTICE"],
        walletShown: true,
        notified: [],
        rewardedFor: [],
        agentRuns: 0,
        consecutiveRunDays: 0,
      }),
    ),
    http.get("*/api/credits", ({ request }) =>
      HttpResponse.json({
        credits: request.headers.get("X-Org-Id") === ACME.id ? 70000 : 1200,
      }),
    ),
    http.get("*/api/credits/auto-top-up", () =>
      HttpResponse.json({ amount: 0, threshold: 0 }),
    ),
  );
});

afterEach(() => {
  server.events.removeListener("request:start", record);
  cleanup();
  held.splice(0).forEach((letOut) => letOut());
  getQueryClient().clear();
  vi.unstubAllEnvs();
  window.localStorage.clear();
});

function remember(org: typeof ACME) {
  storage.set(Key.ACTIVE_ORG, org.id);
  if (org.is_personal) return;
  storage.set(
    Key.LAST_ORGANIZATION,
    JSON.stringify({ id: org.id, name: org.name }),
  );
}

/** The server's list of organizations, held until the test lets it out. */
function holdOrganizations() {
  const { isOut, letOut } = hold();
  server.use(
    http.get("*/api/orgs", async () => {
      await isOut;
      return HttpResponse.json([OWN, ACME]);
    }),
  );
  return () => act(() => letOut());
}

function openLibrary() {
  render(
    <Providers>
      <TrialStatusSync />
      <PlatformChrome>
        <LibraryPage />
      </PlatformChrome>
    </Providers>,
  );
}

async function untilAsked(paths: string[]) {
  await waitFor(() =>
    expect(paths.filter((path) => !timesAsked(path))).toEqual([]),
  );
  await waitFor(() => expect(getQueryClient().isFetching()).toBe(0));
}

function creditsAsked() {
  return asked.filter(({ path }) =>
    ["/credits", "/credits/auto-top-up"].includes(path),
  );
}

// The page's introduction may lie over it, which hides it from role queries.
const wallet = { name: "Usage and credits", hidden: true };

it("asks for what is the same in every organization once, and for credits only in the company", async () => {
  remember(ACME);
  const answerOrganizations = holdOrganizations();
  openLibrary();
  await untilAsked(SAME_IN_ACME);
  const before = asked.length;
  expect(screen.queryByRole("button", wallet)).toBeNull();

  await answerOrganizations();

  await waitFor(() =>
    expect(asked).toContainEqual({ path: "/library/agents", org: ACME.id }),
  );
  expect(await screen.findByRole("button", wallet)).toBeDefined();
  const since = asked.slice(before);
  expect(SAME_IN_ACME.filter((path) => timesAsked(path, since))).toEqual([]);
  expect(SAME_IN_ACME.map((path) => [path, timesAsked(path)])).toEqual(
    // The notice about moved workflows reads the onboarding state for itself.
    SAME_IN_ACME.map((path) => [path, path === "/onboarding" ? 2 : 1]),
  );
  expect(creditsAsked()).toEqual([{ path: "/credits", org: ACME.id }]);
});

it("shows somebody without organizations their balance before their own place has opened", async () => {
  vi.stubEnv("NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS", "false");
  const own = hold();
  server.use(
    http.get("*/api/orgs/default", async () => {
      await own.isOut;
      return HttpResponse.json({ ...OWN, default_team: generalOf(OWN.id) });
    }),
  );
  openLibrary();

  expect(await screen.findByRole("button", wallet)).toBeDefined();
  expect(useOrgTeamStore.getState().isLoaded).toBe(false);
  expect(creditsAsked().map(({ org }) => org)).not.toContain(OWN.id);

  act(() => own.letOut());
  await waitFor(() => expect(useOrgTeamStore.getState().isLoaded).toBe(true));
  expect(screen.getByRole("button", wallet)).toBeDefined();
});

it("holds somebody's own balance back in a browser that is about to open their company for the first time", async () => {
  server.use(
    http.get("*/api/orgs/default", () =>
      HttpResponse.json({
        ...OWN,
        default_team: generalOf(OWN.id),
        covering_org_id: ACME.id,
      }),
    ),
  );
  const answerOrganizations = holdOrganizations();
  const readBalance = vi.spyOn(AutoGPTServerAPI.prototype, "getUserCredit");
  onTestFinished(() => readBalance.mockRestore());
  openLibrary();
  await untilAsked(["/credits", "/onboarding", "/platform-config"]);
  // The wallet and the top-up prompt each have their own balance by now.
  await waitFor(() =>
    expect(readBalance.mock.calls.length).toBeGreaterThanOrEqual(2),
  );
  const balances = await act(() =>
    Promise.all(readBalance.mock.results.map(({ value }) => value)),
  );
  expect(balances).toEqual(balances.map(() => ({ credits: 1200 })));
  expect(screen.queryByRole("button", wallet)).toBeNull();

  await answerOrganizations();

  expect(await screen.findByRole("button", wallet)).toBeDefined();
  expect(useOrgTeamStore.getState().activeOrgID).toBe(ACME.id);
  expect(creditsAsked().at(-1)).toEqual({ path: "/credits", org: ACME.id });
});
