import { getGetFeatureFlagsQueryKey } from "@/app/api/__generated__/endpoints/feature-flags/feature-flags";
import { Providers } from "@/app/providers";
import { ACCOUNT_CLOSED_PATH } from "@/lib/auth/closed-account";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import { ImpersonationState } from "@/lib/impersonation";
import { getQueryClient } from "@/lib/react-query/queryClient";
import { server } from "@/mocks/mock-server";
import { useOrgTeamStore } from "@/services/org-team/store";
import { Key, storage } from "@/services/storage/local-storage";
import { act, cleanup, render } from "@testing-library/react";
import { http, HttpResponse } from "msw";
import type { ReactNode } from "react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";

// The list of organizations, asked for while the flags are still to come.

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

// Past the app's 5 s wait for the flags.
const LATE_MS = 6_000;
const OWN = organization("own-sam", true);
const ACME = organization("acme", false);
const held: (() => void)[] = [];
// What the next lists of organizations are answered with instead, in turn.
const insteads: (() => Response)[] = [];
// Whom each list of organizations was asked for.
const askedFor: string[] = [];
// Every organization the store has ever held, which is what screens read.
const seen = new Set<string>();
let stopWatching = () => {};
let answerFlags: (areOrganizationsOn: boolean) => void;
let holdList: () => void;
let answerList: () => void;

function organization(id: string, isPersonal: boolean) {
  return {
    id,
    name: id,
    slug: id,
    is_personal: isPersonal,
    avatar_url: null,
    member_count: 2,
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

function signInAs(id: string) {
  useAuthStore.setState({
    user: {
      id,
      email: `${id}@example.com`,
      role: "authenticated",
      user_metadata: {},
    },
    isUserLoading: false,
    hasLoadedUser: true,
  });
}

function rememberAcme() {
  storage.set(Key.ACTIVE_ORG, ACME.id);
  storage.set(
    Key.LAST_ORGANIZATION,
    JSON.stringify({ id: ACME.id, name: ACME.name }),
  );
}

async function pass(ms: number) {
  await act(() => vi.advanceTimersByTimeAsync(ms));
}

// Each look moves the clock by a millisecond, so waiting for an answer never
// reaches the 5 s after which the app stops waiting for the flags.
async function until(check: () => void) {
  await act(() => vi.waitFor(check, { timeout: 3_000, interval: 1 }));
}

beforeEach(() => {
  vi.useFakeTimers({
    toFake: ["setTimeout", "clearTimeout", "setInterval", "clearInterval"],
  });
  askedFor.length = 0;
  insteads.length = 0;
  seen.clear();
  vi.stubEnv("NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS", "");
  vi.stubEnv("NEXT_PUBLIC_PW_TEST", "false");
  useOrgTeamStore.setState(useOrgTeamStore.getInitialState());
  stopWatching = useOrgTeamStore.subscribe(({ orgs, activeOrgID }) => {
    orgs.forEach(({ id }) => seen.add(id));
    if (activeOrgID) seen.add(activeOrgID);
  });
  signInAs("sam");
  const flags = new Promise<boolean>((resolve) => {
    answerFlags = resolve;
    held.push(() => resolve(false));
  });
  let isListOut = Promise.resolve();
  holdList = () => {
    isListOut = new Promise((resolve) => {
      answerList = resolve;
      held.push(resolve);
    });
  };
  server.use(
    http.get("*/api/feature-flags", async () =>
      HttpResponse.json({
        flags: { SHOW_ORG_SETTINGS: await flags },
        configured: true,
      }),
    ),
    http.get("*/api/orgs", async () => {
      const who = useAuthStore.getState().user?.id ?? "nobody";
      askedFor.push(who);
      const instead = insteads.shift();
      if (instead) return instead();
      await isListOut;
      return HttpResponse.json(who === "sam" ? [OWN, ACME] : [OWN]);
    }),
    http.get("*/api/orgs/default", () =>
      HttpResponse.json({ ...OWN, default_team: generalOf(OWN.id) }),
    ),
    http.get("*/api/orgs/:orgID/workspaces", ({ params }) =>
      HttpResponse.json([generalOf(String(params.orgID))]),
    ),
    http.get(`*/api/orgs/${ACME.id}`, () =>
      HttpResponse.json({ detail: "Organizations are off" }, { status: 403 }),
    ),
  );
});

afterEach(async () => {
  held.splice(0).forEach((letOut) => letOut());
  await pass(0);
  cleanup();
  stopWatching();
  getQueryClient().clear();
  vi.useRealTimers();
  vi.unstubAllEnvs();
  vi.restoreAllMocks();
  window.localStorage.clear();
});

async function openPage() {
  await act(async () => {
    render(<Providers>Any page</Providers>);
    await vi.advanceTimersByTimeAsync(0);
  });
  await until(() =>
    expect(useOrgTeamStore.getState().personalOrgID).toBe(OWN.id),
  );
}

it("is asked for at once where a company was open last, and opens it without being asked for again", async () => {
  rememberAcme();
  await openPage();
  await until(() => expect(askedFor).toEqual(["sam"]));
  expect(seen).toEqual(new Set());

  act(() => answerFlags(true));

  await until(() =>
    expect(useOrgTeamStore.getState()).toMatchObject({
      activeOrgID: ACME.id,
      isLoaded: true,
    }),
  );
  expect(askedFor).toEqual(["sam"]);
});

it("shows nothing of the company where organizations turn out to be off", async () => {
  rememberAcme();
  await openPage();
  await until(() => expect(askedFor).toEqual(["sam"]));

  act(() => answerFlags(false));

  await until(() =>
    expect(useOrgTeamStore.getState()).toMatchObject({
      activeOrgID: OWN.id,
      isLoaded: true,
    }),
  );
  expect(seen).toEqual(new Set([OWN.id]));
});

it.each([
  ["nothing was open before", () => {}],
  ["their own place was", () => storage.set(Key.ACTIVE_ORG, OWN.id)],
])("waits for the flags where %s", async (_, remember) => {
  remember();
  await openPage();
  expect(askedFor).toEqual([]);

  act(() => answerFlags(true));

  await until(() => expect(askedFor).toEqual(["sam"]));
});

it("waits for the flags while staff act as somebody else", async () => {
  rememberAcme();
  vi.spyOn(ImpersonationState, "get").mockReturnValue("sam");
  await openPage();
  expect(askedFor).toEqual([]);

  act(() => answerFlags(true));

  await until(() => expect(askedFor).toEqual(["sam"]));
});

it("is never used for somebody else who takes over the tab meanwhile", async () => {
  rememberAcme();
  await openPage();
  await until(() => expect(askedFor).toEqual(["sam"]));

  act(() => signInAs("alex"));
  act(() => answerFlags(true));

  await until(() =>
    expect(useOrgTeamStore.getState()).toMatchObject({
      activeOrgID: OWN.id,
      isLoaded: true,
    }),
  );
  expect(askedFor.at(-1)).toBe("alex");
  expect(seen).toEqual(new Set([OWN.id]));
});

it("is still used where the lookup starts over while it is on its way", async () => {
  rememberAcme();
  holdList();
  await openPage();
  await until(() => expect(askedFor).toEqual(["sam"]));
  act(() => answerFlags(true));
  // The lookup waits for the list from here on.
  await until(() =>
    expect(
      getQueryClient()
        .getQueriesData({ queryKey: getGetFeatureFlagsQueryKey() })
        .filter(([, flags]) => flags),
    ).toHaveLength(1),
  );

  act(() => useAuthStore.setState({ isUserLoading: true }));
  act(() => useAuthStore.setState({ isUserLoading: false }));
  act(() => answerList());

  await until(() =>
    expect(useOrgTeamStore.getState().activeOrgID).toBe(ACME.id),
  );
  expect(askedFor).toEqual(["sam"]);
});

it("is asked for anew where organizations are turned on later", async () => {
  rememberAcme();
  await openPage();
  await until(() => expect(askedFor).toEqual(["sam"]));
  act(() => answerFlags(false));
  await until(() =>
    expect(useOrgTeamStore.getState().activeOrgID).toBe(OWN.id),
  );

  server.use(
    http.get("*/api/feature-flags", () =>
      HttpResponse.json({
        flags: { SHOW_ORG_SETTINGS: true },
        configured: true,
      }),
    ),
  );
  void getQueryClient().invalidateQueries({
    queryKey: getGetFeatureFlagsQueryKey(),
  });

  await until(() => expect(askedFor).toEqual(["sam", "sam"]));
});

it("is asked for anew where the flags come after the app stopped waiting for them", async () => {
  rememberAcme();
  await openPage();
  await until(() => expect(askedFor).toEqual(["sam"]));
  await pass(LATE_MS);
  await until(() =>
    expect(useOrgTeamStore.getState().activeOrgID).toBe(OWN.id),
  );

  act(() => answerFlags(true));

  await until(() => expect(askedFor).toEqual(["sam", "sam"]));
});

it.each([
  ["the server failed", () => new HttpResponse(null, { status: 500 })],
  ["nothing got through", () => HttpResponse.error()],
])("is asked for once more where %s before the flags came", async (_, fail) => {
  rememberAcme();
  insteads.push(fail);
  await openPage();
  await until(() => expect(askedFor).toEqual(["sam"]));

  act(() => answerFlags(true));

  await until(() =>
    expect(useOrgTeamStore.getState()).toMatchObject({
      activeOrgID: ACME.id,
      isLoaded: true,
    }),
  );
  expect(askedFor).toEqual(["sam", "sam"]);
});

it("is asked for once more where the server left the company out before the flags came", async () => {
  rememberAcme();
  insteads.push(() => HttpResponse.json([OWN]));
  await openPage();
  await until(() => expect(askedFor).toEqual(["sam"]));

  act(() => answerFlags(true));

  await until(() =>
    expect(useOrgTeamStore.getState()).toMatchObject({
      activeOrgID: ACME.id,
      isLoaded: true,
    }),
  );
  expect(askedFor).toEqual(["sam", "sam"]);
  expect(storage.get(Key.ACTIVE_ORG)).toBe(ACME.id);
});

it("opens their own place, without a third list, where they really lost the company", async () => {
  rememberAcme();
  const withoutAcme = () => HttpResponse.json([OWN]);
  insteads.push(withoutAcme, withoutAcme);
  await openPage();

  act(() => answerFlags(true));

  await until(() =>
    expect(useOrgTeamStore.getState()).toMatchObject({
      activeOrgID: OWN.id,
      isLoaded: true,
    }),
  );
  expect(askedFor).toEqual(["sam", "sam"]);
});

it("is not asked for again and again where the server keeps failing", async () => {
  rememberAcme();
  const fail = () => new HttpResponse(null, { status: 500 });
  insteads.push(fail, fail);
  await openPage();

  act(() => answerFlags(true));

  await until(() => expect(useOrgTeamStore.getState().isLoaded).toBe(true));
  expect(askedFor).toEqual(["sam", "sam"]);
});

it("is not asked for again for an account that is closed", async () => {
  rememberAcme();
  const leave = vi.spyOn(window.location, "replace").mockReturnValue();
  insteads.push(() =>
    HttpResponse.json({ detail: "This account is closed." }, { status: 401 }),
  );
  await openPage();

  act(() => answerFlags(true));

  await until(() => expect(useOrgTeamStore.getState().isLoaded).toBe(true));
  expect(leave).toHaveBeenCalledWith(ACCOUNT_CLOSED_PATH);
  expect(askedFor).toEqual(["sam"]);
});
