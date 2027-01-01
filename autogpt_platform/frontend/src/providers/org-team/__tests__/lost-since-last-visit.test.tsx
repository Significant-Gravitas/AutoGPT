import { Providers } from "@/app/providers";
import { Toaster } from "@/components/molecules/Toast/toaster";
import { ImpersonationState } from "@/lib/impersonation";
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
  waitFor,
} from "@testing-library/react";

import { http, HttpResponse } from "msw";
import type { ReactNode } from "react";
import { toast as sonner } from "sonner";
import {
  afterEach,
  beforeEach,
  describe,
  expect,
  it,
  onTestFinished,
  vi,
} from "vitest";

import { tellOfLostOrganization } from "../tell-of-lost-organization";

// The real one, watched: it says when the app has dealt with the answer.
vi.mock("../tell-of-lost-organization", { spy: true });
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
// As the store has it.
const ACME_OPEN = {
  slug: "acme",
  avatarUrl: null,
  isPersonal: false,
  memberCount: 4,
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

// Its plan covers them, so it opens where nothing else is left.
function coveredByGlobex() {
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

function actingAsSomebodyElse() {
  return vi.spyOn(ImpersonationState, "get").mockReturnValue("user-other");
}

async function openTheApp() {
  startTheApp();
  await waitFor(() =>
    expect(useOrgTeamStore.getState().activeOrgID).not.toBeNull(),
  );
}

// A page load: the store starts empty, as the module does.
function startTheApp() {
  useOrgTeamStore.setState(useOrgTeamStore.getInitialState());
  render(
    <Providers>
      <Toaster />
    </Providers>,
  );
}

function closeTheApp() {
  cleanup();
  sonner.dismiss();
  getQueryClient().clear();
}

const LOST = /^You're no longer in/;

// The app has asked, and has done what the answer called for.
async function theAnswerIsIn() {
  await waitFor(() => expect(tellOfLostOrganization).toHaveBeenCalled());
  await act(async () => {
    await Promise.all(
      vi.mocked(tellOfLostOrganization).mock.results.map(({ value }) => value),
    );
  });
}

function kept() {
  return JSON.parse(storage.get(Key.LAST_ORGANIZATION) ?? "null");
}

beforeEach(() => {
  asked = [];
  vi.mocked(tellOfLostOrganization).mockClear();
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
  vi.useRealTimers();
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
    expect(kept()).toBeNull();

    closeTheApp();
    vi.mocked(tellOfLostOrganization).mockClear();
    await openTheApp();
    await waitFor(() => expect(useOrgTeamStore.getState().isLoaded).toBe(true));
    expect(tellOfLostOrganization).not.toHaveBeenCalled();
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
    await theAnswerIsIn();

    expect(kept()).toBeNull();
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
      await theAnswerIsIn();
      expect(screen.queryByText(LOST)).toBeNull();
      expect(kept()).toEqual({ id: ACME, name });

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
      if (orgs.length > 1) coveredByGlobex();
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
    actingAsSomebodyElse();
    await openTheApp();
    await theAnswerIsIn();

    expect(asked).toEqual([]);
    expect(screen.queryByText(LOST)).toBeNull();
    // It is asked about once they are themselves again.
    expect(kept()).toEqual({ id: ACME, name: "Acme" });
  });

  // They stop, which clears who they act as and reloads the page.
  it.each([
    ["on", true],
    ["off", false],
  ])(
    "isn't what an admin had open as somebody else, with organizations %s for them",
    async (_, isOn) => {
      organizationsAre(true, [PERSONAL, GLOBEX]);
      const acting = actingAsSomebodyElse();
      await openTheApp();
      act(() => useOrgTeamStore.getState().setActiveOrg(GLOBEX.id));
      expect(storage.get(Key.ACTIVE_ORG)).toBe(GLOBEX.id);
      closeTheApp();

      acting.mockRestore();
      organizationsAre(isOn);
      await openTheApp();
      await waitFor(() =>
        expect(useOrgTeamStore.getState().isLoaded).toBe(true),
      );
      expect(useOrgTeamStore.getState().activeOrgID).toBe(PERSONAL.id);
      expect(tellOfLostOrganization).not.toHaveBeenCalled();
      expect(storage.get(Key.ACTIVE_ORG)).not.toBe(GLOBEX.id);
      // Nothing is left of it, so what they open themselves counts again.
      expect(storage.get(Key.LAST_ORGANIZATION)).toBeNull();
      expect(screen.queryByText(LOST)).toBeNull();
    },
  );

  it("isn't asked about for an admin whose browser never kept its name: it may be somebody else's", async () => {
    storage.set(Key.ACTIVE_ORG, ACME);
    acmeAnswers(refuses(REMOVED));
    useAuthStore.setState(({ user }) => ({
      user: user && { ...user, role: "admin" },
    }));
    await openTheApp();
    await theAnswerIsIn();

    expect(asked).toEqual([]);
    expect(screen.queryByText(LOST)).toBeNull();
  });

  it("isn't asked about again when another company's opened and there was no answer", async () => {
    openedAcmeLastTime();
    organizationsAre(true, [PERSONAL, GLOBEX]);
    coveredByGlobex();
    acmeAnswers(refuses("error", 503));
    await openTheApp();
    await theAnswerIsIn();
    expect(asked).not.toEqual([]);
    expect(kept()).toEqual({ id: GLOBEX.id, name: "Globex" });

    closeTheApp();
    asked = [];
    vi.mocked(tellOfLostOrganization).mockClear();
    await openTheApp();
    await waitFor(() => expect(useOrgTeamStore.getState().isLoaded).toBe(true));
    expect(tellOfLostOrganization).not.toHaveBeenCalled();
    expect(screen.queryByText(LOST)).toBeNull();
  });

  it.each(["authenticated", "admin"])(
    "has its name though it opened before the list had it, for somebody just invited (%s)",
    async (role) => {
      useAuthStore.setState(({ user }) => ({
        user: user && { ...user, role },
      }));
      organizationsAre(true);
      await openTheApp();
      act(() => {
        useOrgTeamStore.getState().setActiveOrg(ACME);
        useOrgTeamStore
          .getState()
          .setOrgs([
            ...useOrgTeamStore.getState().orgs,
            { ...ACME_OPEN, id: ACME, name: "Acme" },
          ]);
      });
      expect(kept()).toEqual({ id: ACME, name: "Acme" });

      closeTheApp();
      organizationsAre(false);
      acmeAnswers(refuses(REMOVED));
      await openTheApp();
      expect(await screen.findByText("You're no longer in Acme")).toBeDefined();
    },
  );

  it("stays open, with no message, if they joined it again before the answer came", async () => {
    openedAcmeLastTime();
    organizationsAre(true);
    let answer = () => {};
    const held = new Promise<void>((resolve) => (answer = resolve));
    server.use(
      http.get(`*/api/orgs/${ACME}`, async () => {
        await held;
        return HttpResponse.json({ detail: REMOVED }, { status: 403 });
      }),
    );
    try {
      await openTheApp();
      await waitFor(() => expect(tellOfLostOrganization).toHaveBeenCalled());
      act(() => {
        const { orgs, setOrgs, setActiveOrg } = useOrgTeamStore.getState();
        setOrgs([...orgs, { ...ACME_OPEN, id: ACME, name: "Acme" }]);
        setActiveOrg(ACME);
      });
    } finally {
      answer();
    }
    await theAnswerIsIn();

    expect(useOrgTeamStore.getState().activeOrgID).toBe(ACME);
    expect(screen.queryByText(LOST)).toBeNull();
    expect(kept()).toEqual({ id: ACME, name: "Acme" });
  });

  it("is still kept if the page closes before the server has answered", async () => {
    openedAcmeLastTime();
    organizationsAre(true);
    let answer = () => {};
    const held = new Promise<void>((resolve) => (answer = resolve));
    server.use(
      http.get(`*/api/orgs/${ACME}`, async () => {
        await held;
        return HttpResponse.json({ detail: REMOVED }, { status: 403 });
      }),
    );
    try {
      await openTheApp();
      await waitFor(() => expect(tellOfLostOrganization).toHaveBeenCalled());
      expect(useOrgTeamStore.getState().activeOrgID).toBe(PERSONAL.id);
      expect(kept()).toEqual({ id: ACME, name: "Acme" });
    } finally {
      answer();
    }
    await theAnswerIsIn();
    expect(kept()).toBeNull();
  });

  it("leaves the name of the one that opened instead", async () => {
    openedAcmeLastTime();
    organizationsAre(true, [PERSONAL, GLOBEX]);
    coveredByGlobex();
    acmeAnswers(refuses(REMOVED));
    await openTheApp();
    await theAnswerIsIn();

    expect(kept()).toEqual({ id: GLOBEX.id, name: "Globex" });
  });

  it("is asked about once their own place loads, if that failed at first", async () => {
    openedAcmeLastTime();
    acmeAnswers(refuses(REMOVED));
    server.use(
      http.get(
        "*/api/orgs/default",
        () => HttpResponse.json({ detail: "error" }, { status: 503 }),
        { once: true },
      ),
    );
    startTheApp();
    const again = await screen.findByRole("button", { name: "Try Again" });
    expect(tellOfLostOrganization).not.toHaveBeenCalled();
    fireEvent.click(again);

    expect(await screen.findByText("You're no longer in Acme")).toBeDefined();
  });

  it("is asked about when the server says only later that organizations are on", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    openedAcmeLastTime();
    acmeAnswers(refuses(REMOVED));
    let answerTheFlags = () => {};
    const held = new Promise<void>((resolve) => (answerTheFlags = resolve));
    organizationsAre(true);
    server.use(
      http.get("*/api/feature-flags", async () => {
        await held;
        return HttpResponse.json({
          flags: { "show-org-settings": true, SHOW_ORG_SETTINGS: true },
          configured: true,
        });
      }),
    );
    try {
      startTheApp();
      // The app gives up waiting, and opens their own place meanwhile.
      await act(() => vi.advanceTimersByTimeAsync(6_000));
      await waitFor(() =>
        expect(useOrgTeamStore.getState().activeOrgID).toBe(PERSONAL.id),
      );
      expect(tellOfLostOrganization).not.toHaveBeenCalled();
    } finally {
      answerTheFlags();
    }

    expect(await screen.findByText("You're no longer in Acme")).toBeDefined();
  });

  it("says nothing when the answer comes after a sign-out, though the same person is back", async () => {
    openedAcmeLastTime();
    let answer = () => {};
    const held = new Promise<void>((resolve) => (answer = resolve));
    server.use(
      http.get(`*/api/orgs/${ACME}`, async () => {
        await held;
        return HttpResponse.json({ detail: REMOVED }, { status: 403 });
      }),
    );
    try {
      await openTheApp();
      await waitFor(() => expect(tellOfLostOrganization).toHaveBeenCalled());
      const { user, sessionEpoch } = useAuthStore.getState();
      act(() =>
        useAuthStore.setState({ user: null, sessionEpoch: sessionEpoch + 1 }),
      );
      act(() => useAuthStore.setState({ user }));
    } finally {
      answer();
    }
    await theAnswerIsIn();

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
      onTestFinished(() =>
        server.events.removeListener("request:start", record),
      );
      organizationsAre(isOn);
      storage.set(Key.ACTIVE_ORG, PERSONAL.id);
      const written = vi.spyOn(Storage.prototype, "setItem");
      await openTheApp();
      await waitFor(() =>
        expect(useOrgTeamStore.getState().isLoaded).toBe(true),
      );
      expect(tellOfLostOrganization).not.toHaveBeenCalled();

      expect(paths.filter((path) => path.startsWith("/api/orgs/"))).toEqual(
        paths.filter(
          (path) =>
            path === "/api/orgs/default" ||
            path === `/api/orgs/${PERSONAL.id}/workspaces`,
        ),
      );
      expect(written.mock.calls.map(([key]) => key)).not.toContain(
        Key.LAST_ORGANIZATION,
      );
      expect(screen.queryByText(LOST)).toBeNull();
    },
  );
});
