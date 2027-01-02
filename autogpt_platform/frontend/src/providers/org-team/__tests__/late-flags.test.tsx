import OrganizationSettingsPage from "@/app/(platform)/settings/organization/page";
import TeamPlacePage from "@/app/(platform)/teams/[teamId]/page";
import {
  DESIGN,
  GENERAL,
  ORG_ID,
  ORG_NAME,
} from "@/app/(platform)/teams/__tests__/fixtures";
import AllTeamsPage from "@/app/(platform)/teams/page";
import { Providers } from "@/app/providers";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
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
} from "@testing-library/react";
import { http, HttpResponse } from "msw";
import type { ReactNode } from "react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";

// Nobody says for a while whether organizations are on, so the person's own
// place opens. Then the answer is that they are.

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
vi.mock("nuqs/adapters/next/app", async () => ({
  NuqsAdapter: (await import("nuqs/adapters/testing")).NuqsTestingAdapter,
}));

const leaveFor = vi.hoisted(() => vi.fn());
vi.mock("next/navigation", async (importOriginal) => {
  const router = { push: leaveFor, replace: leaveFor, prefetch: () => {} };
  return {
    ...(await importOriginal<typeof import("next/navigation")>()),
    useParams: () => ({ teamId: "team-design" }),
    useRouter: () => router,
    usePathname: () => window.location.pathname,
    useSearchParams: () => new URLSearchParams(),
  };
});

// Past the app's 5 s wait for the flags.
const LATE_MS = 6_000;
// The longest the app goes before it asks for them again by itself.
const ASK_AGAIN_MS = 60_000;
const NOT_LOADED = "Couldn't load your organizations.";
const OWN = organization("own-sam", "Sam's own", true);
const ACME = organization(ORG_ID, ORG_NAME, false);
const PAGES = [
  ["/settings/organization", OrganizationSettingsPage],
  ["/teams", AllTeamsPage],
  ["/teams/team-design", TeamPlacePage],
] as const;
const realAddress = window.location.href;
let areFlagsOn: boolean;
let isListDown: boolean;
let coveringOrgID: string | null;

function organization(id: string, name: string, isPersonal: boolean) {
  return {
    id,
    name,
    slug: id,
    is_personal: isPersonal,
    avatar_url: null,
    description: null,
    member_count: isPersonal ? 1 : 4,
    created_at: "2026-01-01T00:00:00Z",
  };
}

function down() {
  return HttpResponse.json({ detail: "error" }, { status: 503 });
}

async function pass(ms: number) {
  await act(() => vi.advanceTimersByTimeAsync(ms));
}

async function until(check: () => void) {
  await act(() => vi.waitFor(check, { timeout: 5_000, interval: 5 }));
}

async function openWithoutFlags(address: string, Page: () => ReactNode) {
  window.history.replaceState(null, "", address);
  await act(async () => {
    render(
      <Providers>
        <Page />
      </Providers>,
    );
    await vi.advanceTimersByTimeAsync(0);
  });
  await pass(LATE_MS);
  await until(() =>
    expect(useOrgTeamStore.getState()).toMatchObject({
      activeOrgID: OWN.id,
      isLoaded: true,
    }),
  );
}

async function tryAgain() {
  await until(() => expect(screen.getByText(NOT_LOADED)).toBeDefined());
  fireEvent.click(screen.getByRole("button", { name: "Try Again" }));
}

async function expectPlace(id: string) {
  await until(() =>
    expect(useOrgTeamStore.getState()).toMatchObject({
      activeOrgID: id,
      isLoaded: true,
      standIn: null,
    }),
  );
}

beforeEach(() => {
  vi.useFakeTimers({
    toFake: ["setTimeout", "clearTimeout", "setInterval", "clearInterval"],
  });
  vi.stubEnv("NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS", "");
  vi.stubEnv("NEXT_PUBLIC_PW_TEST", "false");
  leaveFor.mockClear();
  areFlagsOn = false;
  isListDown = false;
  coveringOrgID = null;
  window.localStorage.clear();
  storage.set(Key.ACTIVE_ORG, ACME.id);
  useAuthStore.setState({
    user: {
      id: "sam",
      email: "sam@example.com",
      role: "authenticated",
      user_metadata: {},
    },
    isUserLoading: false,
    hasLoadedUser: true,
  });
  useOrgTeamStore.setState(useOrgTeamStore.getInitialState());
  server.use(
    http.get("*/api/feature-flags", () =>
      areFlagsOn
        ? HttpResponse.json({
            flags: { SHOW_ORG_SETTINGS: true },
            configured: true,
          })
        : down(),
    ),
    http.get("*/api/orgs", () =>
      isListDown ? down() : HttpResponse.json([OWN, ACME]),
    ),
    http.get("*/api/orgs/default", () =>
      HttpResponse.json({
        ...OWN,
        default_team: { ...GENERAL, id: "own-general", org_id: OWN.id },
        covering_org_id: coveringOrgID,
      }),
    ),
    http.get("*/api/orgs/:orgID/workspaces", () =>
      HttpResponse.json([GENERAL, DESIGN]),
    ),
  );
});

afterEach(async () => {
  cleanup();
  await pass(0);
  getQueryClient().clear();
  vi.useRealTimers();
  vi.unstubAllEnvs();
  window.localStorage.clear();
  window.history.replaceState(null, "", realAddress);
  useAuthStore.setState({ user: null, hasLoadedUser: false });
});

it.each(PAGES)(
  "opens %s in the organization they had open, with another try",
  async (address, Page) => {
    await openWithoutFlags(address, Page);

    areFlagsOn = true;
    await tryAgain();

    await expectPlace(ACME.id);
    expect(screen.queryByText(NOT_LOADED)).toBeNull();
    expect(leaveFor).not.toHaveBeenCalled();
  },
);

it.each(PAGES)(
  "opens %s there too where the app finds out by itself",
  async (address, Page) => {
    await openWithoutFlags(address, Page);

    areFlagsOn = true;
    await pass(ASK_AGAIN_MS);

    await expectPlace(ACME.id);
    expect(leaveFor).not.toHaveBeenCalled();
  },
);

it("opens the organization whose plan covers them where nothing was open before", async () => {
  storage.clean(Key.ACTIVE_ORG);
  coveringOrgID = ACME.id;
  await openWithoutFlags("/settings/organization", OrganizationSettingsPage);

  areFlagsOn = true;
  await tryAgain();

  await expectPlace(ACME.id);
  expect(leaveFor).not.toHaveBeenCalled();
});

it("leaves the settings of an organization where their own place was open last", async () => {
  storage.set(Key.ACTIVE_ORG, OWN.id);
  await openWithoutFlags("/settings/organization", OrganizationSettingsPage);

  areFlagsOn = true;
  await tryAgain();

  await expectPlace(OWN.id);
  await until(() => expect(leaveFor).toHaveBeenCalledOnce());
});

it("says so while their organizations can't be loaded, and opens with another try", async () => {
  await openWithoutFlags("/settings/organization", OrganizationSettingsPage);

  areFlagsOn = true;
  isListDown = true;
  await tryAgain();
  await until(() => expect(useOrgTeamStore.getState().standIn).toBe("failed"));
  expect(screen.getByText(NOT_LOADED)).toBeDefined();
  expect(leaveFor).not.toHaveBeenCalled();

  isListDown = false;
  await tryAgain();
  expect(screen.queryByText(NOT_LOADED)).toBeNull();
  await expectPlace(ACME.id);
  expect(leaveFor).not.toHaveBeenCalled();
});

it("moves nobody on any other page", async () => {
  await openWithoutFlags("/home", () => "Home");

  areFlagsOn = true;
  await pass(ASK_AGAIN_MS);

  await until(() => expect(useOrgTeamStore.getState().orgs).toHaveLength(2));
  await expectPlace(OWN.id);
});
