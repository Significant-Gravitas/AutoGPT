import { Providers } from "@/app/providers";
import type { ReactNode } from "react";
import { cleanup, render, screen, waitFor } from "@testing-library/react";
import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import { getQueryClient } from "@/lib/react-query/queryClient";
import { server } from "@/mocks/mock-server";
import { useOrgTeamStore } from "@/services/org-team/store";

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
const requests: string[] = [];

beforeEach(() => {
  requests.length = 0;
  vi.stubEnv("NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS", "");
  vi.stubEnv("NEXT_PUBLIC_PW_TEST", "false");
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
  useOrgTeamStore.setState({
    activeOrgID: "personal-1",
    activeTeamID: null,
    orgs: [],
    teams: [],
    isLoaded: false,
  });
  server.use(
    http.get("*/api/integrations/providers", () => HttpResponse.json([])),
    http.get("*/api/integrations/providers/system", () =>
      HttpResponse.json([]),
    ),
    http.get("*/api/integrations/credentials", () => HttpResponse.json([])),
    http.get("*/api/feature-flags", () => {
      requests.push("flags");
      return HttpResponse.json({ flags: {}, configured: false });
    }),
    http.get("*/api/orgs/default", () => {
      requests.push("org");
      return HttpResponse.json({
        id: "personal-1",
        name: "Personal",
        slug: "personal",
        is_personal: true,
        avatar_url: null,
        member_count: 1,
      });
    }),
    http.get("*/api/orgs/personal-1/workspaces", () => {
      requests.push("team");
      return HttpResponse.json([
        {
          id: "team-1",
          org_id: "personal-1",
          is_default: true,
          is_member: true,
          name: "Default",
          slug: "default",
          join_policy: "OPEN",
        },
      ]);
    }),
  );
});

afterEach(() => {
  cleanup();
  getQueryClient().clear();
  vi.unstubAllEnvs();
});

it.each([null, "personal-1", "old-shared-org"])(
  "loads the personal workspace from saved selection %s",
  async (activeOrgID) => {
    useOrgTeamStore.setState({ activeOrgID });
    getQueryClient().setQueryData(["private-resource"], "stale data");
    render(
      <Providers>
        <span>Workspace ready</span>
      </Providers>,
    );
    await waitFor(
      () =>
        expect(
          screen.getByText("Workspace ready"),
          JSON.stringify(requests),
        ).toBeTruthy(),
      { timeout: 10_000 },
    );
    expect(requests).toEqual(["flags", "org", "team"]);
    expect(getQueryClient().getQueryData(["private-resource"])).toBeUndefined();
    expect(useOrgTeamStore.getState()).toMatchObject({
      activeOrgID: "personal-1",
      activeTeamID: "team-1",
      isLoaded: true,
    });
  },
);
