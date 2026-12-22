import { getV1GetUserCredits } from "@/app/api/__generated__/endpoints/credits/credits";
import { Providers } from "@/app/providers";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import { IMPERSONATION_HEADER_NAME } from "@/lib/constants";
import {
  ImpersonationState,
  setImpersonationViewer,
} from "@/lib/impersonation";
import { getQueryClient } from "@/lib/react-query/queryClient";
import { server } from "@/mocks/mock-server";
import { ORG_HEADER_NAME } from "@/services/org-team/headers";
import { useOrgTeamStore } from "@/services/org-team/store";
import { Key, storage } from "@/services/storage/local-storage";
import { useQuery } from "@tanstack/react-query";
import { cleanup, render, screen } from "@testing-library/react";
import { http, HttpResponse, type JsonBodyType } from "msw";
import type { ReactNode } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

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

// An admin acting as one of their users, on a device where the admin last
// worked in their own company organization. As on the server, a request that
// carries the user's id is answered as the user, and one that names an
// organization its caller isn't in is refused.
const ADMIN = "admin-1";
const USER = "user-1";
const ADMIN_COMPANY = "admin-company";
const USER_ORG = "user-personal";

interface Account {
  // Their organizations, their personal one first.
  orgs: string[];
  credits: number;
}

const ACCOUNTS: Record<string, Account> = {
  [ADMIN]: { orgs: ["admin-personal", ADMIN_COMPANY], credits: 100 },
  [USER]: { orgs: [USER_ORG], credits: 7 },
};

interface Sent {
  path: string;
  actingAs: string | null;
  org: string | null;
}

const sent: Sent[] = [];

function record({ request }: { request: Request }) {
  sent.push({
    path: new URL(request.url).pathname,
    actingAs: request.headers.get(IMPERSONATION_HEADER_NAME),
    org: request.headers.get(ORG_HEADER_NAME),
  });
}

function asTheServer(
  answer: (account: Account, orgID: string) => JsonBodyType,
) {
  return ({ request }: { request: Request }) => {
    const caller = request.headers.get(IMPERSONATION_HEADER_NAME) ?? ADMIN;
    const account = ACCOUNTS[caller];
    const orgID = request.headers.get(ORG_HEADER_NAME) || account.orgs[0];
    if (!account.orgs.includes(orgID)) {
      return HttpResponse.json(
        { detail: "User is not an active member of this organization" },
        { status: 403 },
      );
    }
    return HttpResponse.json(answer(account, orgID));
  };
}

function orgFields(id: string) {
  return {
    id,
    name: id,
    slug: id,
    avatar_url: null,
    description: null,
    is_personal: id.endsWith("-personal"),
    member_count: 1,
    created_at: "2026-01-01T00:00:00Z",
  };
}

function defaultTeam(orgID: string) {
  return {
    id: `${orgID}-team`,
    org_id: orgID,
    is_default: true,
    is_member: true,
    name: "Default",
    slug: "default",
    join_policy: "OPEN",
  };
}

// The credits of whoever the open workspace's requests go out as.
function Page() {
  const isLoaded = useOrgTeamStore((state) => state.isLoaded);
  const credits = useQuery({
    queryKey: ["credits"],
    queryFn: () => getV1GetUserCredits(),
    enabled: isLoaded,
    retry: false,
  });
  if (credits.isError) return <span>Refused</span>;
  if (credits.data?.status !== 200) return <span>Loading</span>;
  return <span>{`Credits: ${credits.data.data.credits}`}</span>;
}

function renderApp() {
  render(
    <Providers>
      <Page />
    </Providers>,
  );
}

function namingAnAdminOrg() {
  return sent.filter((request) => request.org?.startsWith("admin-"));
}

function workspaceLookups() {
  return sent.filter((request) =>
    request.path.startsWith("/api/proxy/api/orgs"),
  );
}

beforeEach(() => {
  sent.length = 0;
  server.events.on("request:start", record);
  vi.stubEnv("NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS", "");
  vi.stubEnv("NEXT_PUBLIC_PW_TEST", "false");
  storage.set(Key.ACTIVE_ORG, ADMIN_COMPANY);
  ImpersonationState.set(USER, ADMIN);
  useAuthStore.setState({
    user: {
      id: ADMIN,
      email: "admin@example.com",
      role: "admin",
      user_metadata: {},
    },
    isUserLoading: false,
    hasLoadedUser: true,
  });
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
    http.get(
      "*/api/integrations/credentials",
      asTheServer(() => []),
    ),
    http.get(
      "*/api/credits",
      asTheServer((account) => ({ credits: account.credits })),
    ),
    http.get("*/api/feature-flags", () =>
      HttpResponse.json({ flags: {}, configured: false }),
    ),
    http.get(
      "*/api/orgs/default",
      asTheServer((account) => ({
        ...orgFields(account.orgs[0]),
        default_team: defaultTeam(account.orgs[0]),
      })),
    ),
    http.get(
      "*/api/orgs",
      asTheServer((account) => account.orgs.map(orgFields)),
    ),
    http.get(
      "*/api/orgs/:orgID/workspaces",
      asTheServer((_, orgID) => [defaultTeam(orgID)]),
    ),
  );
});

afterEach(() => {
  server.events.removeListener("request:start", record);
  cleanup();
  getQueryClient().clear();
  ImpersonationState.clear();
  useAuthStore.setState({ user: null });
  setImpersonationViewer(null);
  vi.unstubAllEnvs();
  vi.restoreAllMocks();
  window.localStorage.clear();
});

describe("an admin acting as a user", () => {
  it("opens the user's workspace with organizations off", async () => {
    renderApp();

    expect(await screen.findByText("Credits: 7")).toBeDefined();
    expect(useOrgTeamStore.getState()).toMatchObject({
      activeOrgID: USER_ORG,
      activeTeamID: `${USER_ORG}-team`,
    });
    expect(namingAnAdminOrg()).toEqual([]);
    expect(workspaceLookups()).toEqual([
      expect.objectContaining({ actingAs: USER }),
    ]);
  });

  it("opens the user's organization with organizations on, not the one the admin left open", async () => {
    vi.stubEnv("NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS", "true");

    renderApp();

    expect(await screen.findByText("Credits: 7")).toBeDefined();
    expect(useOrgTeamStore.getState().activeOrgID).toBe(USER_ORG);
    expect(namingAnAdminOrg()).toEqual([]);
    expect(workspaceLookups().length).toBeGreaterThan(0);
    expect(
      workspaceLookups().filter((request) => request.actingAs !== USER),
    ).toEqual([]);
  });
});
