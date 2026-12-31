import { Providers } from "@/app/providers";
import { Toaster } from "@/components/molecules/Toast/toaster";
import { ImpersonationState } from "@/lib/impersonation";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import { getQueryClient } from "@/lib/react-query/queryClient";
import { server } from "@/mocks/mock-server";
import { useOrgTeamStore } from "@/services/org-team/store";
import { Key, storage } from "@/services/storage/local-storage";
import { act, cleanup, render, screen, waitFor } from "@testing-library/react";
import { http, HttpResponse } from "msw";
import type { ReactNode } from "react";
import { toast as sonner } from "sonner";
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

// Somebody opens the app after they lost the organization this browser had open
// the last time. Nothing refuses them on the way: with their only organization
// gone, organizations are off for the account.
const ACME = "org-acme";
const PERSONAL = {
  id: "org-own",
  name: "sam",
  slug: "sam",
  is_personal: true,
  avatar_url: null,
  member_count: 1,
};
const GLOBEX = {
  ...PERSONAL,
  id: "org-globex",
  name: "Globex",
  slug: "globex",
  is_personal: false,
  member_count: 4,
};
const REMOVED = "User is not an active member of this organization";
const DELETED = "This organization has been deleted";
const SWITCHED_OFF =
  "Organization collaboration is not enabled for this account";

let asked: (string | null)[];

// What the server says to a request that names Acme.
function acmeAnswers(answer: () => Response) {
  server.use(
    http.get(`*/api/orgs/${ACME}`, ({ request }) => {
      asked.push(request.headers.get("X-Org-Id"));
      return answer();
    }),
  );
}

function refuses(detail: string, status = 403) {
  return () => HttpResponse.json({ detail }, { status });
}

function organizationsAre(isOn: boolean, orgs = [PERSONAL]) {
  server.use(
    http.get("*/api/feature-flags", () =>
      HttpResponse.json({
        flags: { "show-org-settings": isOn, SHOW_ORG_SETTINGS: isOn },
        configured: true,
      }),
    ),
    http.get("*/api/orgs", () => HttpResponse.json(orgs)),
  );
}

function openedAcmeLastTime() {
  storage.set(Key.ACTIVE_ORG, ACME);
  storage.set(
    Key.LAST_ORGANIZATION,
    JSON.stringify({ id: ACME, name: "Acme" }),
  );
}

// A page load: the store starts empty, as the module does.
async function openTheApp() {
  useOrgTeamStore.setState(useOrgTeamStore.getInitialState());
  render(
    <Providers>
      <Toaster />
    </Providers>,
  );
  await waitFor(() =>
    expect(useOrgTeamStore.getState().activeOrgID).not.toBeNull(),
  );
}

function closeTheApp() {
  cleanup();
  sonner.dismiss();
  getQueryClient().clear();
}

const LOST = /^You're no longer in/;

beforeEach(() => {
  asked = [];
  vi.stubEnv("NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS", "");
  vi.stubEnv("NEXT_PUBLIC_PW_TEST", "false");
  useAuthStore.setState({
    user: {
      id: "user-sam",
      email: "sam@example.com",
      role: "authenticated",
      user_metadata: {},
    },
    isUserLoading: false,
    hasLoadedUser: true,
  });
  organizationsAre(false);
  server.use(
    http.get("*/api/integrations/providers", () => HttpResponse.json([])),
    http.get("*/api/integrations/providers/system", () =>
      HttpResponse.json([]),
    ),
    http.get("*/api/integrations/credentials", () => HttpResponse.json([])),
    http.get("*/api/orgs/default", () =>
      HttpResponse.json({
        ...PERSONAL,
        covering_org_id: null,
        default_team: {
          id: "team-own",
          org_id: PERSONAL.id,
          is_default: true,
          is_member: true,
          name: "General",
          slug: "general",
          join_policy: "OPEN",
        },
      }),
    ),
    http.get("*/api/orgs/:orgId/workspaces", () => HttpResponse.json([])),
  );
});

afterEach(() => {
  closeTheApp();
  vi.unstubAllEnvs();
  vi.restoreAllMocks();
  window.localStorage.clear();
});

describe("the organization this browser had open the last time", () => {
  it.each([
    [
      "removed them",
      REMOVED,
      "You were removed. You're back in your personal account.",
    ],
    [
      "was deleted",
      DELETED,
      "This organization has been deleted. You're back in your personal account.",
    ],
  ])("%s: the next visit says so, once", async (_, detail, says) => {
    openedAcmeLastTime();
    acmeAnswers(refuses(detail));
    await openTheApp();

    expect(await screen.findByText("You're no longer in Acme")).toBeDefined();
    expect(screen.getByText(says)).toBeDefined();
    expect(asked).toEqual([ACME]);
    expect(storage.get(Key.LAST_ORGANIZATION)).toBeNull();

    closeTheApp();
    await openTheApp();
    expect(screen.queryByText(LOST)).toBeNull();
    expect(asked).toEqual([ACME]);
  });

  it("has no name in a browser from before that was kept", async () => {
    storage.set(Key.ACTIVE_ORG, ACME);
    acmeAnswers(refuses(REMOVED));
    await openTheApp();

    expect(
      await screen.findByText("You're no longer in your organization"),
    ).toBeDefined();
  });

  // Staff switched organizations off for the account.
  it("still has them: nothing is said, and it isn't asked again", async () => {
    openedAcmeLastTime();
    acmeAnswers(refuses(SWITCHED_OFF));
    await openTheApp();

    await waitFor(() =>
      expect(storage.get(Key.LAST_ORGANIZATION)).toBeNull(),
    );
    expect(screen.queryByText(LOST)).toBeNull();
    expect(asked).toEqual([ACME]);
  });

  it.each([
    ["off", false, "Acme"],
    ["on", true, "Acme"],
    ["off, and no name kept", false, null],
  ])(
    "can't be asked about, with organizations %s: nothing is guessed, and the next visit asks again",
    async (_, isOn, name) => {
      openedAcmeLastTime();
      if (!name) storage.clean(Key.LAST_ORGANIZATION);
      organizationsAre(isOn);
      let isDown = true;
      acmeAnswers(() =>
        isDown ? refuses("error", 503)() : refuses(REMOVED)(),
      );
      await openTheApp();
      await waitFor(() => expect(asked.length).toBeGreaterThan(0));
      // Its answer has come once the app has nothing else to do.
      await act(() => new Promise((resolve) => setTimeout(resolve, 50)));
      expect(screen.queryByText(LOST)).toBeNull();

      isDown = false;
      closeTheApp();
      await openTheApp();
      expect(
        await screen.findByText(
          `You're no longer in ${name ?? "your organization"}`,
        ),
      ).toBeDefined();
    },
  );

  it.each([
    ["their own place", [PERSONAL], " You're back in your personal account."],
    ["another company's", [PERSONAL, GLOBEX], ""],
  ])(
    "is gone while organizations are on, and %s opens",
    async (_, orgs, andBack) => {
      openedAcmeLastTime();
      organizationsAre(true, orgs);
      if (orgs.length > 1) {
        server.use(
          http.get("*/api/orgs/default", () =>
            HttpResponse.json({
              ...PERSONAL,
              covering_org_id: GLOBEX.id,
              default_team: null,
            }),
          ),
        );
      }
      acmeAnswers(refuses(REMOVED));
      await openTheApp();

      expect(await screen.findByText("You're no longer in Acme")).toBeDefined();
      expect(
        screen.getByText(`You were removed.${andBack}`, { exact: true }),
      ).toBeDefined();
    },
  );

  it("isn't asked about while an admin acts as somebody else", async () => {
    openedAcmeLastTime();
    acmeAnswers(refuses(REMOVED));
    vi.spyOn(ImpersonationState, "get").mockReturnValue("user-other");
    await openTheApp();
    await act(() => new Promise((resolve) => setTimeout(resolve, 50)));

    expect(asked).toEqual([]);
    expect(screen.queryByText(LOST)).toBeNull();
  });
});

describe("somebody who never had a company's organization open", () => {
  it.each([
    ["off", false],
    ["on", true],
  ])(
    "is asked about nothing, and nothing new is kept, with organizations %s",
    async (_, isOn) => {
      const paths: string[] = [];
      function record({ request }: { request: Request }) {
        paths.push(new URL(request.url).pathname.replace("/api/proxy", ""));
      }
      server.events.on("request:start", record);
      organizationsAre(isOn);
      storage.set(Key.ACTIVE_ORG, PERSONAL.id);
      const kept = vi.spyOn(Storage.prototype, "setItem");
      await openTheApp();
      await act(() => new Promise((resolve) => setTimeout(resolve, 50)));
      server.events.removeListener("request:start", record);

      expect(paths.filter((path) => path.startsWith("/api/orgs/"))).toEqual(
        paths.filter(
          (path) =>
            path === "/api/orgs/default" ||
            path === `/api/orgs/${PERSONAL.id}/workspaces`,
        ),
      );
      expect(kept.mock.calls.map(([key]) => key)).not.toContain(
        Key.LAST_ORGANIZATION,
      );
      expect(screen.queryByText(LOST)).toBeNull();
    },
  );
});
