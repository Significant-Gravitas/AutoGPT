import { Providers } from "@/app/providers";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import type { User } from "@/lib/auth/types";
import { getQueryClient } from "@/lib/react-query/queryClient";
import { server } from "@/mocks/mock-server";
import { useOrgTeamStore } from "@/services/org-team/store";
import { Key, storage } from "@/services/storage/local-storage";
import {
  act,
  cleanup,
  fireEvent,
  render,
  screen,
  waitFor,
} from "@testing-library/react";
import { http, HttpResponse } from "msw";
import { type ReactNode, useEffect, useState } from "react";
import { renderToString } from "react-dom/server";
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

function organizationsAre(on: boolean) {
  server.use(
    http.get("*/api/feature-flags", () =>
      HttpResponse.json({
        flags: { SHOW_ORG_SETTINGS: on },
        configured: true,
      }),
    ),
  );
}

let mounts = 0;

// A page holding something the user typed: rebuilt, it would lose it.
function Draft() {
  const [draft, setDraft] = useState("");
  useEffect(() => {
    mounts += 1;
  }, []);
  return (
    <input
      aria-label="Draft"
      value={draft}
      onChange={(event) => setDraft(event.target.value)}
    />
  );
}

function draftField() {
  return screen.getByRole("textbox", { name: "Draft" }) as HTMLInputElement;
}

beforeEach(() => {
  mounts = 0;
  vi.stubEnv("NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS", "");
  vi.stubEnv("NEXT_PUBLIC_PW_TEST", "false");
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
  server.use(
    http.get("*/api/integrations/providers", () => HttpResponse.json([])),
    http.get("*/api/integrations/providers/system", () =>
      HttpResponse.json([]),
    ),
    http.get("*/api/integrations/credentials", () => HttpResponse.json([])),
    http.get("*/api/orgs/default", () =>
      HttpResponse.json({
        ...PERSONAL_ORG,
        default_team: teamsOf(PERSONAL_ORG.id)[0],
      }),
    ),
    http.get("*/api/orgs", () => HttpResponse.json([PERSONAL_ORG, TEAM_ORG])),
    http.get("*/api/orgs/:orgID/workspaces", ({ params }) =>
      HttpResponse.json(teamsOf(String(params.orgID))),
    ),
  );
  organizationsAre(false);
});

afterEach(() => {
  cleanup();
  getQueryClient().clear();
  vi.unstubAllEnvs();
  window.localStorage.clear();
});

describe("the page on the server", () => {
  it.each([
    {
      session: "signed out",
      auth: { user: null, isUserLoading: false, hasLoadedUser: false },
    },
    {
      // Every request a signed-in user makes renders this way: the session
      // only resolves in the browser.
      session: "still loading",
      auth: { user: null, isUserLoading: true, hasLoadedUser: false },
    },
  ])("is in the HTML with the session $session", ({ auth }) => {
    useAuthStore.setState(auth);

    const html = renderToString(
      <Providers>
        <h1>Featured workflows</h1>
      </Providers>,
    );

    expect(html).toContain("<h1>Featured workflows</h1>");
    expect(html).not.toContain("Loading your workspace");
  });
});

describe("signing in", () => {
  async function signIn() {
    act(() => {
      useAuthStore.setState({
        user: MEMBER,
        isUserLoading: false,
        hasLoadedUser: true,
      });
    });
    await waitFor(() => expect(useOrgTeamStore.getState().isLoaded).toBe(true));
  }

  it("keeps the page mounted, and what was typed, while the personal workspace loads", async () => {
    render(
      <Providers>
        <Draft />
      </Providers>,
    );
    fireEvent.change(draftField(), { target: { value: "half a sentence" } });

    await signIn();

    expect(useOrgTeamStore.getState().activeOrgID).toBe(PERSONAL_ORG.id);
    expect(mounts).toBe(1);
    expect(draftField().value).toBe("half a sentence");
  });

  it("keeps the page mounted while the session resolves and a saved team organization opens, and rebuilds it on a switch", async () => {
    organizationsAre(true);
    storage.set(Key.ACTIVE_ORG, TEAM_ORG.id);
    // A page load: the session is still being checked. (A tab that knows it
    // is signed out clears the saved organization.)
    useAuthStore.setState({ isUserLoading: true });
    render(
      <Providers>
        <Draft />
      </Providers>,
    );
    fireEvent.change(draftField(), { target: { value: "half a sentence" } });

    await signIn();

    expect(useOrgTeamStore.getState().activeOrgID).toBe(TEAM_ORG.id);
    expect(mounts).toBe(1);
    expect(draftField().value).toBe("half a sentence");

    act(() => useOrgTeamStore.getState().setActiveOrg(PERSONAL_ORG.id));

    await waitFor(() => expect(mounts).toBe(2));
    expect(draftField().value).toBe("");
  });
});
