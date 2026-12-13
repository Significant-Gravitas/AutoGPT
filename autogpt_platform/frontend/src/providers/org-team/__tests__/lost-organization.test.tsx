import { SESSION_LIST_REFETCH_INTERVAL_MS } from "@/app/(platform)/copilot/useSessionList";
import { Providers } from "@/app/providers";
import { RecentChats } from "@/components/layout/AppSidebar/components/RecentChats/RecentChats";
import {
  groupedRead,
  type SidebarChat,
} from "@/components/layout/AppSidebar/components/RecentChats/__tests__/sidebarBackend";
import { SidebarProvider } from "@/components/molecules/Sidebar/Sidebar";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import type { User } from "@/lib/auth/types";
import { getQueryClient } from "@/lib/react-query/queryClient";
import { server } from "@/mocks/mock-server";
import { ORG_HEADER_NAME } from "@/services/org-team/header-names";
import { useOrgTeamStore } from "@/services/org-team/store";
import { Key, storage } from "@/services/storage/local-storage";
import { act, cleanup, render, screen } from "@testing-library/react";
import { http, HttpResponse } from "msw";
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
// What the server answers in an organization the caller can no longer act in
// (`get_request_context`).
const NOT_A_MEMBER = "User is not an active member of this organization";
const DELETED = "This organization has been deleted";

const CHATS: Record<string, SidebarChat[]> = {
  [TEAM_ORG.id]: [{ id: "acme-chat", title: "Acme launch plan" }],
  [PERSONAL_ORG.id]: [{ id: "own-chat", title: "My own notes" }],
};

// React Query retries a failed read three times, 1, 2 and 4 seconds apart.
const RETRIES_MS = 7_000;

interface SentRequest {
  path: string;
  orgID: string | null;
  refused: boolean;
}

// Every request the app sent, in order, with the organization it named.
let sent: SentRequest[] = [];
// The organization the server refuses from now on, and why.
let refusal: { orgID: string; detail: string } | null = null;
// The member is removed as soon as the server has listed their organizations.
let removedAfterListing = false;

function teamsOf(orgID: string) {
  return [
    {
      id: `${orgID}-general`,
      org_id: orgID,
      is_default: true,
      is_member: true,
      name: "General",
      slug: "general",
      join_policy: "OPEN",
    },
  ];
}

function serveTheMember() {
  server.use(
    // As the server checks every request: one naming a refused organization
    // is refused, whatever it asks for.
    http.all("*/api/*", ({ request }) => {
      const orgID = request.headers.get(ORG_HEADER_NAME);
      const refused = refusal !== null && orgID === refusal.orgID;
      sent.push({ path: new URL(request.url).pathname, orgID, refused });
      if (refusal && refused) {
        return HttpResponse.json({ detail: refusal.detail }, { status: 403 });
      }
    }),
    http.get("*/api/feature-flags", () =>
      HttpResponse.json({
        flags: { SHOW_ORG_SETTINGS: true },
        configured: false,
      }),
    ),
    http.get("*/api/orgs/default", () =>
      HttpResponse.json({
        ...PERSONAL_ORG,
        default_team: teamsOf(PERSONAL_ORG.id)[0],
      }),
    ),
    http.get("*/api/orgs", () => {
      const listed = refusal ? [PERSONAL_ORG] : [PERSONAL_ORG, TEAM_ORG];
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

function openTheApp() {
  // A page load: the session is still being checked. (A tab that knows it is
  // signed out clears the saved organization.)
  useAuthStore.setState({ isUserLoading: true });
  render(
    <Providers>
      <SidebarProvider>
        <RecentChats />
      </SidebarProvider>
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

beforeEach(() => {
  vi.useFakeTimers({ shouldAdvanceTime: true });
  vi.stubEnv("NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS", "");
  vi.stubEnv("NEXT_PUBLIC_PW_TEST", "false");
  sent = [];
  refusal = null;
  removedAfterListing = false;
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
  });
  // The member had the team organization open when they last used the app.
  storage.set(Key.ACTIVE_ORG, TEAM_ORG.id);
  serveTheMember();
});

afterEach(() => {
  cleanup();
  getQueryClient().clear();
  vi.unstubAllEnvs();
  vi.useRealTimers();
  window.localStorage.clear();
});

describe("an organization the server stops letting the member use", () => {
  it.each([
    { why: "the member is removed from it", detail: NOT_A_MEMBER },
    { why: "it is deleted", detail: DELETED },
  ])(
    "when $why while it is open, its first refused read takes the app to the personal organization, and nothing asks in it again",
    async ({ detail }) => {
      openTheApp();
      expect(await screen.findByText("Acme launch plan")).toBeDefined();

      refusal = { orgID: TEAM_ORG.id, detail };
      await passTime(SESSION_LIST_REFETCH_INTERVAL_MS);

      expect(await screen.findByText("My own notes")).toBeDefined();
      expect(screen.queryByText("Acme launch plan")).toBeNull();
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

  it("when its team list is refused as it opens, the personal organization opens instead, and nothing else asks in it", async () => {
    removedAfterListing = true;

    openTheApp();

    expect(await screen.findByText("My own notes")).toBeDefined();
    await passTime(RETRIES_MS + SESSION_LIST_REFETCH_INTERVAL_MS);
    expect(namingTheTeamOrg(sent).map((request) => request.path)).toEqual([
      "/api/proxy/api/orgs/acme/workspaces",
    ]);
    expect(useOrgTeamStore.getState().activeOrgID).toBe(PERSONAL_ORG.id);
  });
});
