import { act, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { useOrgTeamStore } from "@/services/org-team/store";

const { passthrough, user, servedFlags } = vi.hoisted(() => ({
  passthrough: ({ children }: { children: React.ReactNode }) => children,
  user: { id: "flagged-user" },
  servedFlags: { value: {} as Record<string, boolean> },
}));

vi.mock("@/lib/auth/hooks/useAuth", () => ({
  useAuth: () => ({ user, isLoggedIn: true, isUserLoading: false }),
}));
vi.mock("@/lib/autogpt-server-api/context", () => ({
  BackendAPIProvider: passthrough,
}));
vi.mock("@/providers/agent-credentials/credentials-provider", () => ({
  default: passthrough,
}));
vi.mock("@/providers/onboarding/onboarding-provider", () => ({
  default: passthrough,
}));
vi.mock("@/providers/posthog/posthog-provider", () => ({
  PostHogProvider: passthrough,
  PostHogPageViewTracker: () => null,
  PostHogUserTracker: () => null,
}));
vi.mock("@/components/monitor/SentryUserTracker", () => ({
  SentryUserTracker: () => null,
}));
vi.mock("@/services/analytics/AdsConversionTracker", () => ({
  AdsConversionTracker: () => null,
}));
vi.mock("next-themes", () => ({ ThemeProvider: passthrough }));
vi.mock("nuqs/adapters/next/app", () => ({ NuqsAdapter: passthrough }));
vi.mock("@/services/feature-flags/flag-source", () => ({
  useFlagSource: (key: string) => ({
    value: servedFlags.value[key],
    resolved: key in servedFlags.value,
  }),
}));

import { Providers } from "../providers";

beforeEach(() => {
  delete process.env.NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS;
  servedFlags.value = { SHOW_ORG_SETTINGS: true };
  useOrgTeamStore.getState().clearContext();
});

afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
  useOrgTeamStore.getState().clearContext();
});

it.each(["enabled", "disabled", "timeout"])(
  "renders the page and leaves the saved shared scope unread while the flag service is pending, then resolves %s",
  async (resolution) => {
    servedFlags.value = {};
    if (resolution === "timeout") vi.useFakeTimers();
    // Saved by an earlier visit; this page load's store starts empty.
    window.localStorage.setItem("active-org-id", "shared-org");
    window.localStorage.setItem("active-team-id", "shared-team");
    const fetchMock = vi.fn().mockImplementation((url: string) => {
      const personal = url.includes("personal-org") || url.endsWith("/default");
      const org = {
        id: personal ? "personal-org" : "shared-org",
        name: personal ? "Personal" : "Shared",
        slug: personal ? "personal" : "shared",
        is_personal: personal,
        avatar_url: null,
        member_count: personal ? 1 : 2,
      };
      return Promise.resolve({
        ok: true,
        json: async () => ({
          data: url.endsWith("/workspaces")
            ? [
                {
                  id: personal ? "default-team" : "shared-team",
                  name: personal ? "General" : "Shared team",
                  slug: "team",
                  is_default: personal,
                  join_policy: "OPEN",
                  org_id: org.id,
                  is_member: true,
                },
              ]
            : url.endsWith("/default")
              ? {
                  ...org,
                  default_team: {
                    id: "default-team",
                    name: "General",
                    slug: "team",
                    is_default: true,
                    join_policy: "OPEN",
                    org_id: org.id,
                    is_member: true,
                  },
                }
              : [org],
        }),
      });
    });
    vi.stubGlobal("fetch", fetchMock);
    const { rerender } = render(
      <Providers>
        <span>resource actions</span>
      </Providers>,
    );

    expect(screen.getByText("resource actions")).toBeDefined();
    expect(screen.queryByText("Loading your workspace…")).toBeNull();
    // Only the personal lookup, asked for beside the flag request in case
    // the flag answers off.
    expect(fetchMock.mock.calls.map(([url]) => url)).toEqual([
      "/api/proxy/api/orgs/default",
    ]);
    expect(useOrgTeamStore.getState()).toMatchObject({
      activeOrgID: null,
      activeTeamID: null,
      isLoaded: false,
    });
    expect(window.localStorage.getItem("active-org-id")).toBe("shared-org");
    expect(window.localStorage.getItem("active-team-id")).toBe("shared-team");

    if (resolution === "timeout") {
      await act(() => vi.advanceTimersByTimeAsync(5000));
      vi.useRealTimers();
    } else {
      servedFlags.value = { SHOW_ORG_SETTINGS: resolution === "enabled" };
      rerender(
        <Providers>
          <span>resource actions</span>
        </Providers>,
      );
    }
    await waitFor(() => expect(useOrgTeamStore.getState().isLoaded).toBe(true));
    expect(screen.getByText("resource actions")).toBeDefined();

    const enabled = resolution === "enabled";
    // On: the saved organization, once the server's list holds it. Off or
    // unknown: the server's personal organization and its default team.
    expect(useOrgTeamStore.getState()).toMatchObject({
      activeOrgID: enabled ? "shared-org" : "personal-org",
      activeTeamID: enabled ? null : "default-team",
      switchCount: 0,
    });
    const urls = fetchMock.mock.calls.map(([url]) => url);
    if (enabled) expect(urls).toContain("/api/proxy/api/orgs");
    else expect(urls).not.toContain("/api/proxy/api/orgs");
    // Deleted only on a real answer of off: a timed-out flag may yet be on.
    expect(window.localStorage.getItem("active-org-id")).toBe(
      resolution === "disabled" ? null : "shared-org",
    );
  },
);

it("lets organization initialization observe the enabled flag in the real provider tree", async () => {
  delete process.env.NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS;
  window.localStorage.setItem("active-org-id", "shared-org");
  const fetchMock = vi.fn().mockImplementation((url: string) =>
    Promise.resolve({
      ok: true,
      json: async () => ({
        data: url.endsWith("/workspaces")
          ? []
          : [
              {
                id: "shared-org",
                name: "Shared",
                slug: "shared",
                is_personal: false,
                avatar_url: null,
                member_count: 2,
              },
            ],
      }),
    }),
  );
  vi.stubGlobal("fetch", fetchMock);

  render(
    <Providers>
      <span>app content</span>
    </Providers>,
  );
  await waitFor(() => expect(useOrgTeamStore.getState().isLoaded).toBe(true));

  expect(useOrgTeamStore.getState().activeOrgID).toBe("shared-org");
  expect(fetchMock.mock.calls.map(([url]) => url)).toContain(
    "/api/proxy/api/orgs",
  );
  expect(fetchMock.mock.calls.map(([url]) => url)).not.toContain(
    "/api/proxy/api/orgs/default",
  );
});
