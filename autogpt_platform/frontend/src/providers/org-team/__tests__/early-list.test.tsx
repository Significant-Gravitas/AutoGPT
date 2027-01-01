import { getGetFeatureFlagsQueryKey } from "@/app/api/__generated__/endpoints/feature-flags/feature-flags";
import { Providers } from "@/app/providers";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import { getQueryClient } from "@/lib/react-query/queryClient";
import { server } from "@/mocks/mock-server";
import { useOrgTeamStore } from "@/services/org-team/store";
import { Key, storage } from "@/services/storage/local-storage";
import { act, cleanup, render, waitFor } from "@testing-library/react";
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

const OWN = organization("own-sam", true);
const ACME = organization("acme", false);
const held: (() => void)[] = [];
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

beforeEach(() => {
  askedFor.length = 0;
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

afterEach(() => {
  cleanup();
  stopWatching();
  held.splice(0).forEach((letOut) => letOut());
  getQueryClient().clear();
  vi.unstubAllEnvs();
  window.localStorage.clear();
});

async function openPage() {
  render(<Providers>Any page</Providers>);
  await waitFor(() =>
    expect(useOrgTeamStore.getState().personalOrgID).toBe(OWN.id),
  );
}

it("is asked for at once where a company was open last, and opens it without being asked for again", async () => {
  rememberAcme();
  await openPage();
  await waitFor(() => expect(askedFor).toEqual(["sam"]));
  expect(seen).toEqual(new Set());

  act(() => answerFlags(true));

  await waitFor(() =>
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
  await waitFor(() => expect(askedFor).toEqual(["sam"]));

  act(() => answerFlags(false));

  await waitFor(() =>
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

  await waitFor(() => expect(askedFor).toEqual(["sam"]));
});

it("is never used for somebody else who takes over the tab meanwhile", async () => {
  rememberAcme();
  await openPage();
  await waitFor(() => expect(askedFor).toEqual(["sam"]));

  act(() => signInAs("alex"));
  act(() => answerFlags(true));

  await waitFor(() =>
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
  await waitFor(() => expect(askedFor).toEqual(["sam"]));
  act(() => answerFlags(true));
  // The lookup waits for the list from here on.
  await waitFor(() =>
    expect(
      getQueryClient()
        .getQueriesData({ queryKey: getGetFeatureFlagsQueryKey() })
        .filter(([, flags]) => flags),
    ).toHaveLength(1),
  );

  act(() => useAuthStore.setState({ isUserLoading: true }));
  act(() => useAuthStore.setState({ isUserLoading: false }));
  act(() => answerList());

  await waitFor(() =>
    expect(useOrgTeamStore.getState().activeOrgID).toBe(ACME.id),
  );
  expect(askedFor).toEqual(["sam"]);
});

it("is asked for anew where organizations are turned on later", async () => {
  rememberAcme();
  await openPage();
  await waitFor(() => expect(askedFor).toEqual(["sam"]));
  act(() => answerFlags(false));
  await waitFor(() =>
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
  await act(() =>
    getQueryClient().invalidateQueries({
      queryKey: getGetFeatureFlagsQueryKey(),
    }),
  );

  await waitFor(() => expect(askedFor).toEqual(["sam", "sam"]));
});
