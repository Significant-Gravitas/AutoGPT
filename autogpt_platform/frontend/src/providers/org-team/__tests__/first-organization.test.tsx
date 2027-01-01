import {
  getGetV1GetNotificationPreferencesQueryKey,
  getGetV1GetUserTimezoneQueryKey,
} from "@/app/api/__generated__/endpoints/auth/auth";
import {
  getGetV1GetNotificationPreferencesMockHandler,
  getGetV1GetUserTimezoneMockHandler,
} from "@/app/api/__generated__/endpoints/auth/auth.msw";
import { getListExpertsQueryKey } from "@/app/api/__generated__/endpoints/experts/experts";
import {
  getGetV1ListCredentialsQueryKey,
  getGetV1ListProvidersQueryKey,
} from "@/app/api/__generated__/endpoints/integrations/integrations";
import { getGetV1ListProvidersMockHandler } from "@/app/api/__generated__/endpoints/integrations/integrations.msw";
import {
  getGetV2GetUserProfileQueryKey,
  getGetV2ListMySubmissionsQueryKey,
  getGetV2ListStoreAgentsQueryKey,
} from "@/app/api/__generated__/endpoints/store/store";
import { Providers } from "@/app/providers";
import SettingsPreferencesPage from "@/app/(platform)/settings/account/page";
import SettingsIntegrationsPage from "@/app/(platform)/settings/integrations/page";
import { ConnectServiceDialog } from "@/components/contextual/IntegrationsPanel/components/ConnectServiceDialog/ConnectServiceDialog";
import { getTeamScopedQueryKey } from "@/components/contextual/TeamPicker/helpers";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import { getQueryClient } from "@/lib/react-query/queryClient";
import { server } from "@/mocks/mock-server";
import { useOrgTeamStore } from "@/services/org-team/store";
import { Key, storage } from "@/services/storage/local-storage";
import { mockAccountDeletionAPI } from "@/tests/integrations/account-deletion-fixtures";
import {
  act,
  cleanup,
  render,
  screen,
  waitFor,
  within,
} from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MotionGlobalConfig } from "framer-motion";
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
vi.mock("nuqs/adapters/next/app", async () => ({
  NuqsAdapter: (await import("nuqs/adapters/testing")).NuqsTestingAdapter,
}));

const OWN = organization("own-sam", true);
const ACME = organization("acme", false);
const GLOBEX = organization("globex", false);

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

const STAYS: Record<string, readonly unknown[]> = {
  "their profile": getGetV2GetUserProfileQueryKey(),
  "what they are told about": getGetV1GetNotificationPreferencesQueryKey(),
  "their time zone": getGetV1GetUserTimezoneQueryKey(),
  "the services there are": getGetV1ListProvidersQueryKey(),
  "the Marketplace's workflows": getGetV2ListStoreAgentsQueryKey({
    featured: true,
  }),
};
const GOES: Record<string, readonly unknown[]> = {
  connections: getGetV1ListCredentialsQueryKey(),
  experts: getListExpertsQueryKey(),
  "what they have submitted": getGetV2ListMySubmissionsQueryKey(),
  "the Marketplace's workflows as one organization asked for them":
    getTeamScopedQueryKey(
      getGetV2ListStoreAgentsQueryKey({ search_query: "invoices" }),
      null,
      null,
    ),
  "something nobody has thought of": ["/api/made-up"],
};
const EVERYTHING = { ...STAYS, ...GOES };

function load(queries = EVERYTHING) {
  for (const key of Object.values(queries))
    getQueryClient().setQueryData(key, { status: 200, data: "loaded" });
}

function loaded() {
  return Object.keys(EVERYTHING).filter(
    (name) => getQueryClient().getQueryData(EVERYTHING[name]) !== undefined,
  );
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

function signOut() {
  useAuthStore.setState({ user: null });
}

// Answers held back, each until it is let out or the test is over.
const held: (() => void)[] = [];

function hold() {
  let letOut!: () => void;
  const isOut = new Promise<void>((resolve) => {
    letOut = resolve;
  });
  held.push(letOut);
  return { isOut, letOut };
}

// Lets out the server's list of organizations, as last asked for.
let listOrganizations: () => void;

function holdOrganizations() {
  const { isOut, letOut } = hold();
  listOrganizations = letOut;
  const asked = vi.fn();
  server.use(
    http.get("*/api/orgs", async () => {
      asked();
      await isOut;
      return HttpResponse.json([OWN, ACME, GLOBEX]);
    }),
  );
  return asked;
}

async function openHeld(orgID: string) {
  act(() => listOrganizations());
  await waitFor(() => {
    expect(useOrgTeamStore.getState().activeOrgID).toBe(orgID);
    expect(useOrgTeamStore.getState().isLoaded).toBe(true);
  });
}

async function showPage(page: ReactNode) {
  const asked = holdOrganizations();
  render(<Providers>{page}</Providers>);
  await waitFor(() => expect(asked).toHaveBeenCalled());
}

beforeEach(() => {
  // What leaves the page is gone at once, not after its animation.
  MotionGlobalConfig.skipAnimations = true;
  vi.stubEnv("NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS", "true");
  useOrgTeamStore.setState(useOrgTeamStore.getInitialState());
  storage.set(Key.ACTIVE_ORG, ACME.id);
  signInAs("sam");
  server.use(
    http.get("*/api/orgs/default", () =>
      HttpResponse.json({ ...OWN, default_team: generalOf(OWN.id) }),
    ),
    http.get("*/api/orgs/:orgID/workspaces", ({ params }) =>
      HttpResponse.json([generalOf(String(params.orgID))]),
    ),
  );
});

afterEach(() => {
  cleanup();
  held.splice(0).forEach((letOut) => letOut());
  MotionGlobalConfig.skipAnimations = false;
  getQueryClient().clear();
  vi.unstubAllEnvs();
  window.localStorage.clear();
});

describe("what has loaded when a page's first organization opens", () => {
  it("stays where it is the same in every organization, and nothing else does", async () => {
    await showPage(<p>Any page</p>);
    load();

    await openHeld(ACME.id);

    expect(loaded()).toEqual(Object.keys(STAYS));
  });

  it("is waited for where it is on its way, and not asked for twice", async () => {
    await showPage(<p>Any page</p>);
    const { isOut, letOut } = hold();
    const read = vi.fn(async () => {
      await isOut;
      return "their profile";
    });
    const profile = getQueryClient().fetchQuery({
      queryKey: getGetV2GetUserProfileQueryKey(),
      queryFn: read,
    });

    await openHeld(ACME.id);
    letOut();

    expect(await profile).toBe("their profile");
    expect(read).toHaveBeenCalledTimes(1);
  });

  it("is asked for again where it had failed", async () => {
    await showPage(<p>Any page</p>);
    const profile = {
      queryKey: getGetV2GetUserProfileQueryKey(),
      queryFn: () => Promise.reject(new Error("No answer")),
      retry: false,
    };
    await getQueryClient().prefetchQuery(profile);
    expect(getQueryClient().getQueryState(profile.queryKey)?.status).toBe(
      "error",
    );

    await openHeld(ACME.id);

    expect(getQueryClient().getQueryState(profile.queryKey)?.status).toBe(
      "pending",
    );
  });
});

describe("everything that has loaded goes", () => {
  it("when another organization opens after the first", async () => {
    await showPage(<p>Any page</p>);
    await openHeld(ACME.id);
    load();

    act(() => useOrgTeamStore.getState().setActiveOrg(GLOBEX.id));

    await waitFor(() => expect(loaded()).toEqual([]));
  });

  it("when one opens in place of one they have lost", async () => {
    await showPage(<p>Any page</p>);
    await openHeld(ACME.id);
    act(() => useOrgTeamStore.getState().dropScope());
    await waitFor(() => expect(loaded()).toEqual([]));
    storage.set(Key.ACTIVE_ORG, GLOBEX.id);
    const asked = holdOrganizations();
    act(() => useOrgTeamStore.getState().retryLookup());
    await waitFor(() => expect(asked).toHaveBeenCalled());
    load();

    await openHeld(GLOBEX.id);

    expect(loaded()).toEqual([]);
  });

  it.each([
    { how: "somebody else takes over the tab", leave: () => {} },
    { how: "somebody else signs in after a sign-out", leave: signOut },
  ])("when $how before one has opened", async ({ leave }) => {
    await showPage(<p>Any page</p>);
    act(leave);
    const asked = holdOrganizations();
    act(() => signInAs("alex"));
    await waitFor(() => expect(asked).toHaveBeenCalled());
    storage.set(Key.ACTIVE_ORG, ACME.id);
    load();

    await openHeld(ACME.id);

    expect(loaded()).toEqual([]);
  });

  it("when the page was opened signed out", async () => {
    signOut();
    const asked = holdOrganizations();
    render(<Providers>Any page</Providers>);
    act(() => signInAs("sam"));
    await waitFor(() => expect(asked).toHaveBeenCalled());
    storage.set(Key.ACTIVE_ORG, ACME.id);
    load();

    await openHeld(ACME.id);

    expect(loaded()).toEqual([]);
  });
});

describe("what somebody is in the middle of as their company opens", () => {
  it.each([
    ["where nobody is asked whose it will be", false],
    ["on the whole Integrations page", true],
  ])(
    "is still there: a key half typed for a service, %s",
    async (_, isWholePage) => {
      server.use(
        getGetV1ListProvidersMockHandler([
          {
            name: "notion",
            description: "Notes",
            supported_auth_types: ["api_key"],
            service: "notion",
          },
        ]),
      );
      if (isWholePage) {
        await showPage(<SettingsIntegrationsPage />);
        await userEvent.click(
          (
            await screen.findAllByRole("button", { name: "Connect Service" })
          )[0],
        );
      } else
        await showPage(<ConnectServiceDialog open onOpenChange={() => {}} />);
      const dialog = within(await screen.findByRole("dialog"));
      await userEvent.click(
        await dialog.findByRole("button", { name: /^Notion/ }),
      );
      const key = await screen.findByLabelText<HTMLInputElement>("API key");
      await userEvent.type(key, "half a k");

      // Asked again, the list would take as long as a real one does.
      const { isOut } = hold();
      server.use(
        http.get("*/api/integrations/providers", async () => {
          await isOut;
          return HttpResponse.json([]);
        }),
      );
      await openHeld(ACME.id);
      await userEvent.type(key, "ey");

      expect(screen.getByLabelText("API key")).toBe(key);
      expect(key.value).toBe("half a key");
    },
  );

  it("is still there: Delete account", async () => {
    mockAccountDeletionAPI();
    server.use(
      getGetV1GetNotificationPreferencesMockHandler(),
      getGetV1GetUserTimezoneMockHandler({ timezone: "UTC" }),
    );
    await showPage(<SettingsPreferencesPage />);
    await userEvent.click(
      await screen.findByRole("button", { name: "Delete account" }),
    );
    const named = { name: "Why are you leaving?" };
    const dialog = await screen.findByRole("dialog", named);
    const reason = within(dialog).getAllByRole("radio")[0];
    await userEvent.click(reason);

    await openHeld(ACME.id);

    expect(screen.getByRole("dialog", named)).toBe(dialog);
    expect(reason.getAttribute("aria-checked")).toBe("true");
  });
});
