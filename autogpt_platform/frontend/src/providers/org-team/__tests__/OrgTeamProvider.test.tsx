import { getGetV2ListUserOrganizationsMockHandler401 } from "@/app/api/__generated__/endpoints/orgs/orgs.msw";
import { normalizeOrg } from "@/services/org-team/normalize";
import { http, HttpResponse } from "msw";
import { Key, storage } from "@/services/storage/local-storage";
import { resetClientRequestFailureLog } from "@/app/api/mutators/request-failure-log";
import { AccountMenu } from "@/components/layout/Navbar/components/AccountMenu/AccountMenu";
import { server } from "@/mocks/mock-server";
import { useOrgTeamStore } from "@/services/org-team/store";
import {
  getOrgContextHeaders,
  ORG_HEADER_NAME,
} from "@/services/org-team/headers";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import { getQueryClient } from "@/lib/react-query/queryClient";
import {
  act,
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";
import { useQuery } from "@tanstack/react-query";
import userEvent from "@testing-library/user-event";
import {
  afterEach,
  beforeEach,
  describe,
  expect,
  it,
  onTestFinished,
  vi,
} from "vitest";

const { useAuthMock } = vi.hoisted(() => ({
  useAuthMock: vi.fn(),
}));

vi.mock("@/lib/auth/hooks/useAuth", () => ({
  useAuth: useAuthMock,
}));

// The flag vendor has answered with no value: an unset env override then
// means the flag's default, not a vendor that is still loading.
vi.mock("@/services/feature-flags/flag-source", () => ({
  useFlagSource: () => ({ value: undefined, resolved: true }),
}));

// The menu asks the same address whether the person may create one, and
// whether a plan waits. Without it, every request there is the provider's.
vi.mock("@/services/org-team/useCanCreateOrganization", () => ({
  useCanCreateOrganization: () => false,
}));
vi.mock("@/components/contextual/StartOrganization/useWaitingPlan", () => ({
  useWaitingPlan: () => ({ plan: null, isLoading: false, refetch: vi.fn() }),
}));

import OrgTeamProvider from "../OrgTeamProvider";

// GET /api/orgs responds in snake_case — mocks must match the wire shape.
const PERSONAL_ORG_API = {
  id: "org-personal",
  name: "Jane's Org",
  slug: "jane",
  avatar_url: "https://example.com/personal.png",
  description: null,
  is_personal: true,
  member_count: 1,
  created_at: "2026-01-01T00:00:00Z",
};

const COMPANY_ORG_API = {
  id: "org-company",
  name: "Acme Inc",
  slug: "acme",
  avatar_url: "https://example.com/acme.png",
  description: null,
  is_personal: false,
  member_count: 12,
  created_at: "2026-01-01T00:00:00Z",
};

// GET /api/orgs/default: the personal organization with its default team,
// which is all organizations off needs to open the workspace.
const PERSONAL_DEFAULT_API = {
  ...PERSONAL_ORG_API,
  default_team: {
    id: "team-default",
    name: "General",
    slug: "general",
    description: null,
    is_default: true,
    join_policy: "OPEN",
    org_id: PERSONAL_ORG_API.id,
    member_count: 1,
    is_member: true,
    created_at: "2026-01-01T00:00:00Z",
  },
};

// The provider's own fetch leaves times as strings.
const PERSONAL_ORG = {
  ...normalizeOrg({
    ...PERSONAL_ORG_API,
    created_at: new Date(PERSONAL_ORG_API.created_at),
  }),
  createdAt: PERSONAL_ORG_API.created_at,
};
const COMPANY_ORG = {
  ...normalizeOrg({
    ...COMPANY_ORG_API,
    created_at: new Date(COMPANY_ORG_API.created_at),
  }),
  createdAt: COMPANY_ORG_API.created_at,
};

function mockLoggedIn() {
  useAuthMock.mockReturnValue({
    isLoggedIn: true,
    user: { id: "user-1" },
    isUserLoading: false,
  });
}

function mockLoggedOut() {
  useAuthMock.mockReturnValue({
    isLoggedIn: false,
    user: null,
    isUserLoading: false,
  });
}

function mockSessionHydrating() {
  useAuthMock.mockReturnValue({
    isLoggedIn: false,
    user: null,
    isUserLoading: true,
  });
}

function isWorkspacesUrl(url: unknown) {
  return typeof url === "string" && url.includes("/workspaces");
}

// The provider fetches orgs first, then the active org's teams. Route by
// URL so a single stub serves both without teams polluting the org list.
function mockOrgsResponse(orgs: unknown, ok = true) {
  const fetchMock = vi.fn().mockImplementation((url: unknown) =>
    Promise.resolve({
      ok,
      json: async () => ({ data: isWorkspacesUrl(url) ? [] : orgs }),
    }),
  );
  vi.stubGlobal("fetch", fetchMock);
  return fetchMock;
}

function renderProvider() {
  render(
    <OrgTeamProvider>
      <span>app content</span>
    </OrgTeamProvider>,
  );
}

async function waitForOrgs() {
  await waitFor(() => {
    expect(useOrgTeamStore.getState().isLoaded).toBe(true);
  });
}

beforeEach(() => {
  window.localStorage.clear();
  useOrgTeamStore.setState({
    activeOrgID: null,
    activeTeamID: null,
    orgs: [],
    teams: [],
    isLoaded: false,
  });
});

afterEach(() => {
  resetClientRequestFailureLog();
  vi.clearAllMocks();
});

describe("OrgTeamProvider", () => {
  beforeEach(() => {
    process.env.NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS = "true";
    window.localStorage.clear();
    useOrgTeamStore.setState({
      activeOrgID: null,
      activeTeamID: null,
      orgs: [],
      teams: [],
      isLoaded: false,
    });
  });

  afterEach(() => {
    delete process.env.NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS;
    vi.unstubAllGlobals();
    vi.clearAllMocks();
  });

  it.each(["false", undefined])(
    "renders at once, opens the server's own personal workspace from its one answer and deletes a saved shared scope unread when the flag is %s",
    async (flagValue) => {
      if (flagValue === undefined) {
        delete process.env.NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS;
      } else {
        process.env.NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS = flagValue;
      }
      mockLoggedIn();
      window.localStorage.setItem("active-org-id", COMPANY_ORG.id);
      window.localStorage.setItem("active-team-id", "team-company");
      window.localStorage.setItem("unrelated-preference", "preserved");
      const resetQueries = vi.spyOn(getQueryClient(), "resetQueries");
      const fetchMock = vi.fn().mockImplementation((url: string) =>
        Promise.resolve({
          ok: true,
          json: async () => ({
            // The team list answers with another team, so a workspace opened
            // from it rather than from /default would show.
            data: url.endsWith("/default")
              ? PERSONAL_DEFAULT_API
              : [
                  {
                    id: "team-from-the-list",
                    name: "General",
                    slug: "general",
                    is_default: true,
                    join_policy: "OPEN",
                    org_id: PERSONAL_ORG.id,
                    is_member: true,
                  },
                ],
          }),
        }),
      );
      vi.stubGlobal("fetch", fetchMock);

      render(
        <OrgTeamProvider>
          <span>personal content</span>
        </OrgTeamProvider>,
      );
      expect(screen.getByText("personal content")).toBeDefined();
      expect(useOrgTeamStore.getState().activeOrgID).toBeNull();
      await waitForOrgs();

      expect(useOrgTeamStore.getState()).toMatchObject({
        activeOrgID: PERSONAL_ORG.id,
        activeTeamID: "team-default",
        orgs: [PERSONAL_ORG],
        isLoaded: true,
      });
      // One request opens it: no team list. The other asks whether they are
      // still in the organization that was saved.
      await waitFor(() =>
        expect(
          fetchMock.mock.calls
            .map(([url]) => url)
            .filter((url) => url.startsWith("/api/proxy/api/orgs")),
        ).toEqual([
          "/api/proxy/api/orgs/default",
          `/api/proxy/api/orgs/${COMPANY_ORG.id}`,
        ]),
      );
      // Nothing was scoped before the first load, so nothing is refetched.
      expect(resetQueries).not.toHaveBeenCalled();
      expect(window.localStorage.getItem("active-org-id")).toBeNull();
      expect(window.localStorage.getItem("active-team-id")).toBeNull();
      expect(window.localStorage.getItem("unrelated-preference")).toBe(
        "preserved",
      );
      expect(screen.getByText("personal content")).toBeDefined();
      resetQueries.mockRestore();
    },
  );

  it("does not restore a cached shared workspace if the personal lookup fails", async () => {
    process.env.NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS = "false";
    mockLoggedIn();
    useOrgTeamStore.setState({
      activeOrgID: COMPANY_ORG.id,
      orgs: [COMPANY_ORG],
      isLoaded: true,
    });
    mockOrgsResponse(null, false);

    render(
      <OrgTeamProvider>
        <span>resource actions</span>
      </OrgTeamProvider>,
    );
    await screen.findByText("We couldn't load your workspace.");

    expect(screen.queryByText("resource actions")).toBeNull();
    expect(useOrgTeamStore.getState().activeOrgID).toBeNull();
    expect(useOrgTeamStore.getState().orgs).toEqual([]);
  });

  // The API refuses a closed or banned account on every route, the personal
  // workspace lookup included. Its page has to render anyway: the
  // account-closed screen offers Keep my account, and /logout signs a banned
  // account out.
  const CLOSED = { detail: "This account is closed." };
  const BANNED = { detail: { code: "account_banned" } };

  function jsonResponse(status: number, body: unknown) {
    return new Response(JSON.stringify(body), {
      status,
      headers: { "Content-Type": "application/json" },
    });
  }

  // A real Response for every request, so the app's other refusal handling
  // runs too: a redirect counts if any request made it.
  function refuseEveryRequest(status: number, body: unknown) {
    vi.stubGlobal(
      "fetch",
      vi
        .fn()
        .mockImplementation(() => Promise.resolve(jsonResponse(status, body))),
    );
  }

  function spyOnRedirects(path: string) {
    window.history.replaceState({}, "", path);
    return vi
      .spyOn(window.location, "replace")
      .mockImplementation(() => undefined);
  }

  it.each([
    {
      account: "closed",
      path: "/account-closed",
      status: 401,
      body: CLOSED,
      goesTo: null,
    },
    {
      account: "closed",
      path: "/home",
      status: 401,
      body: CLOSED,
      goesTo: "/account-closed",
    },
    {
      account: "banned",
      path: "/home",
      status: 403,
      body: BANNED,
      goesTo: "/logout?reason=banned",
    },
  ])(
    "renders a $account account's page on $path instead of a workspace error",
    async ({ path, status, body, goesTo }) => {
      process.env.NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS = "false";
      mockLoggedIn();
      const replace = spyOnRedirects(path);
      refuseEveryRequest(status, body);

      try {
        render(
          <OrgTeamProvider>
            <span>account page</span>
          </OrgTeamProvider>,
        );

        expect(screen.getByText("account page")).toBeDefined();
        // The provider marks the workspace loaded once it has handled the
        // refusal, so any redirect the refusal causes has happened by then.
        await waitForOrgs();
        expect(screen.getByText("account page")).toBeDefined();
        expect(
          screen.queryByText("We couldn't load your workspace."),
        ).toBeNull();
        await waitFor(() => {
          const urls = replace.mock.calls.map(([url]) => url);
          if (goesTo === null) {
            expect(urls).toEqual([]);
          } else {
            expect(urls).toContain(goesTo);
            expect(urls.every((url) => url === goesTo)).toBe(true);
          }
        });
      } finally {
        replace.mockRestore();
        window.history.replaceState({}, "", "/");
      }
    },
  );

  it.each([
    {
      answer: "no default team",
      body: { ...PERSONAL_ORG_API, default_team: null },
    },
    {
      answer: "a default team the caller isn't in",
      body: {
        ...PERSONAL_DEFAULT_API,
        default_team: {
          ...PERSONAL_DEFAULT_API.default_team,
          is_member: false,
        },
      },
    },
  ])(
    "shows the workspace error when the personal workspace answers with $answer",
    async ({ body }) => {
      process.env.NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS = "false";
      mockLoggedIn();
      const fetchMock = vi
        .fn()
        .mockImplementation(() =>
          Promise.resolve(jsonResponse(200, { data: body })),
        );
      vi.stubGlobal("fetch", fetchMock);

      render(
        <OrgTeamProvider>
          <span>app content</span>
        </OrgTeamProvider>,
      );

      await screen.findByText("We couldn't load your workspace.");
      expect(useOrgTeamStore.getState().activeOrgID).toBeNull();
      // The answer settles it: the team list isn't asked.
      expect(
        fetchMock.mock.calls
          .map(([url]) => url)
          .filter((url) => url.startsWith("/api/proxy/api/orgs")),
      ).toEqual(["/api/proxy/api/orgs/default"]);
    },
  );

  it("asks the team list for the default team when the answer has no default_team at all, as an older server's hasn't", async () => {
    process.env.NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS = "false";
    mockLoggedIn();
    const fetchMock = vi.fn().mockImplementation((url: string) =>
      Promise.resolve(
        jsonResponse(200, {
          data: url.endsWith("/default")
            ? PERSONAL_ORG_API
            : [
                {
                  id: "team-from-the-list",
                  name: "General",
                  slug: "general",
                  is_default: true,
                  join_policy: "OPEN",
                  org_id: PERSONAL_ORG.id,
                  is_member: true,
                },
              ],
        }),
      ),
    );
    vi.stubGlobal("fetch", fetchMock);

    renderProvider();
    await waitForOrgs();

    expect(useOrgTeamStore.getState()).toMatchObject({
      activeOrgID: PERSONAL_ORG.id,
      activeTeamID: "team-from-the-list",
    });
    expect(
      fetchMock.mock.calls
        .map(([url]) => url)
        .filter((url) => url.startsWith("/api/proxy/api/orgs")),
    ).toEqual([
      "/api/proxy/api/orgs/default",
      `/api/proxy/api/orgs/${PERSONAL_ORG.id}/workspaces`,
    ]);
  });

  it("keeps the workspace error for a refusal that isn't about the account", async () => {
    process.env.NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS = "false";
    mockLoggedIn();
    const replace = spyOnRedirects("/home");
    refuseEveryRequest(401, { detail: { code: "session_revoked" } });
    // An ended session is checked with the auth backend, as any refused
    // request's is; a stand-in answers so nothing is left running.
    const realValidateSession = useAuthStore.getState().validateSession;
    const validateSession = vi.fn().mockResolvedValue(true);
    useAuthStore.setState({ validateSession });

    try {
      render(
        <OrgTeamProvider>
          <span>account page</span>
        </OrgTeamProvider>,
      );

      await screen.findByText("We couldn't load your workspace.");
      expect(screen.queryByText("account page")).toBeNull();
      await waitFor(() =>
        expect(validateSession).toHaveBeenCalledWith({ force: true }),
      );
    } finally {
      useAuthStore.setState({ validateSession: realValidateSession });
      replace.mockRestore();
      window.history.replaceState({}, "", "/");
    }
  });

  // The API refuses anything but the personal scope without organizations, so
  // a shared organization open when they turn off can't stay in use while the
  // personal lookup runs, or stall there if it never answers.
  it("closes a shared organization at once when organizations turn off, before the personal lookup answers", async () => {
    mockLoggedIn();
    useOrgTeamStore.setState({
      activeOrgID: COMPANY_ORG.id,
      orgs: [COMPANY_ORG, PERSONAL_ORG],
      isLoaded: true,
    });
    let answerLookup: (value: unknown) => void = () => {};
    vi.stubGlobal(
      "fetch",
      vi.fn().mockImplementation((url: string) => {
        if (url.endsWith("/default")) {
          return new Promise((resolve) => {
            answerLookup = resolve;
          });
        }
        const orgID = url.includes(COMPANY_ORG.id)
          ? COMPANY_ORG.id
          : PERSONAL_ORG.id;
        return Promise.resolve({
          ok: true,
          json: async () => ({
            data: isWorkspacesUrl(url)
              ? [
                  {
                    id:
                      orgID === COMPANY_ORG.id
                        ? "team-company"
                        : "team-default",
                    name: "General",
                    slug: "general",
                    is_default: true,
                    join_policy: "OPEN",
                    org_id: orgID,
                    is_member: true,
                  },
                ]
              : [COMPANY_ORG_API, PERSONAL_ORG_API],
          }),
        });
      }),
    );
    const { rerender } = render(
      <OrgTeamProvider>
        <span>app content</span>
      </OrgTeamProvider>,
    );
    await waitForOrgs();
    expect(useOrgTeamStore.getState().activeOrgID).toBe(COMPANY_ORG.id);
    const switchesBefore = useOrgTeamStore.getState().switchCount;

    process.env.NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS = "false";
    rerender(
      <OrgTeamProvider>
        <span>app content</span>
      </OrgTeamProvider>,
    );

    expect(useOrgTeamStore.getState()).toMatchObject({
      activeOrgID: null,
      isLoaded: false,
      switchCount: switchesBefore + 1,
    });
    expect(getOrgContextHeaders()).toEqual({});
    expect(screen.getByText("app content")).toBeDefined();

    await act(async () => {
      answerLookup({
        ok: true,
        json: async () => ({ data: PERSONAL_DEFAULT_API }),
      });
    });
    await waitFor(() =>
      expect(useOrgTeamStore.getState()).toMatchObject({
        activeOrgID: PERSONAL_ORG.id,
        activeTeamID: "team-default",
        isLoaded: true,
      }),
    );
    expect(useOrgTeamStore.getState().switchCount).toBe(switchesBefore + 1);
  });

  it("discards in-flight shared-org results when the flag turns off", async () => {
    mockLoggedIn();
    useOrgTeamStore.setState({ activeOrgID: COMPANY_ORG.id });
    let finishOldRequest: ((value: unknown) => void) | undefined;
    vi.stubGlobal(
      "fetch",
      vi.fn().mockImplementation((url: string) => {
        if (url === "/api/proxy/api/orgs") {
          return new Promise((resolve) => {
            finishOldRequest = resolve;
          });
        }
        return Promise.resolve({
          ok: true,
          json: async () => ({
            data: url.endsWith("/default")
              ? PERSONAL_DEFAULT_API
              : [
                  {
                    id: "team-default",
                    name: "General",
                    slug: "general",
                    is_default: true,
                    join_policy: "OPEN",
                    org_id: PERSONAL_ORG.id,
                    is_member: true,
                  },
                ],
          }),
        });
      }),
    );
    const { rerender } = render(
      <OrgTeamProvider>
        <span>resource actions</span>
      </OrgTeamProvider>,
    );

    process.env.NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS = "false";
    rerender(
      <OrgTeamProvider>
        <span>resource actions</span>
      </OrgTeamProvider>,
    );
    await waitFor(() =>
      expect(useOrgTeamStore.getState().activeOrgID).toBe(PERSONAL_ORG.id),
    );
    finishOldRequest?.({
      ok: true,
      json: async () => ({ data: [COMPANY_ORG_API] }),
    });
    await screen.findByText("resource actions");

    expect(useOrgTeamStore.getState().orgs).toEqual([PERSONAL_ORG]);
    expect(useOrgTeamStore.getState().activeOrgID).toBe(PERSONAL_ORG.id);
  });

  it("restores personal scope when a pending mutation selects a shared org after the flag turns off", async () => {
    mockLoggedIn();
    useOrgTeamStore.setState({ activeOrgID: COMPANY_ORG.id });
    const fetchMock = vi.fn().mockImplementation((url: string) =>
      Promise.resolve({
        ok: true,
        json: async () => ({
          data: url.endsWith("/default")
            ? PERSONAL_DEFAULT_API
            : isWorkspacesUrl(url)
              ? [
                  {
                    id: "team-default",
                    name: "General",
                    slug: "general",
                    is_default: true,
                    join_policy: "OPEN",
                    org_id: PERSONAL_ORG.id,
                    is_member: true,
                  },
                ]
              : [COMPANY_ORG_API, PERSONAL_ORG_API],
        }),
      }),
    );
    vi.stubGlobal("fetch", fetchMock);
    let finishMutation!: () => void;
    const pendingMutation = new Promise<void>((resolve) => {
      finishMutation = resolve;
    }).then(() => useOrgTeamStore.getState().setActiveOrg(COMPANY_ORG.id));
    const { rerender } = render(
      <OrgTeamProvider>
        <span>resource actions</span>
      </OrgTeamProvider>,
    );

    process.env.NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS = "false";
    rerender(
      <OrgTeamProvider>
        <span>resource actions</span>
      </OrgTeamProvider>,
    );
    await screen.findByText("resource actions");
    expect(useOrgTeamStore.getState().activeOrgID).toBe(PERSONAL_ORG.id);
    fetchMock.mockClear();

    await act(async () => {
      finishMutation();
      await pendingMutation;
    });
    await screen.findByText("resource actions");
    expect(useOrgTeamStore.getState()).toMatchObject({
      activeOrgID: PERSONAL_ORG.id,
      activeTeamID: "team-default",
      isLoaded: true,
    });
    expect(fetchMock).not.toHaveBeenCalledWith(
      `/api/proxy/api/orgs/${COMPANY_ORG.id}/workspaces`,
      expect.anything(),
    );

    act(() => useOrgTeamStore.getState().setActiveTeam("stale-shared-team"));
    await screen.findByText("resource actions");
    expect(useOrgTeamStore.getState().activeTeamID).toBe("team-default");
    // Without organizations nothing is saved: the late selections go too.
    expect(window.localStorage.getItem("active-org-id")).toBeNull();
    expect(window.localStorage.getItem("active-team-id")).toBeNull();
  });

  it("renders children, normalizes the snake_case response, and defaults the active org to the personal org on login", async () => {
    mockLoggedIn();
    const fetchMock = mockOrgsResponse([COMPANY_ORG_API, PERSONAL_ORG_API]);

    renderProvider();

    expect(screen.getByText("app content")).toBeDefined();
    await waitForOrgs();

    expect(fetchMock).toHaveBeenCalled();
    const state = useOrgTeamStore.getState();
    expect(state.orgs).toEqual([COMPANY_ORG, PERSONAL_ORG]);
    expect(state.activeOrgID).toBe(PERSONAL_ORG.id);
  });

  it("fetches the active org's teams and maps them into the store (camelCase, no active team)", async () => {
    mockLoggedIn();
    const fetchMock = vi.fn().mockImplementation((url: unknown) =>
      Promise.resolve({
        ok: true,
        json: async () => ({
          data: isWorkspacesUrl(url)
            ? [
                {
                  id: "team-default",
                  name: "General",
                  slug: "general",
                  description: null,
                  is_default: true,
                  join_policy: "OPEN",
                  org_id: PERSONAL_ORG.id,
                  is_member: true,
                  member_count: 3,
                  created_at: "2026-01-01T00:00:00Z",
                  last_used_at: "2026-12-14T11:00:00Z",
                },
                {
                  id: "team-private",
                  name: "Secret",
                  slug: "secret",
                  description: null,
                  is_default: false,
                  join_policy: "PRIVATE",
                  org_id: PERSONAL_ORG.id,
                  is_member: false,
                  member_count: 2,
                  created_at: "2026-01-01T00:00:00Z",
                },
              ]
            : [PERSONAL_ORG],
        }),
      }),
    );
    vi.stubGlobal("fetch", fetchMock);

    render(
      <OrgTeamProvider>
        <span>app content</span>
      </OrgTeamProvider>,
    );

    await waitFor(() => {
      expect(useOrgTeamStore.getState().teams).toHaveLength(1);
    });
    expect(fetchMock).toHaveBeenCalledWith(
      `/api/proxy/api/orgs/${PERSONAL_ORG.id}/workspaces`,
      expect.objectContaining({
        headers: {
          "Content-Type": "application/json",
          "X-Org-Id": PERSONAL_ORG.id,
          "X-Team-Id": "",
        },
      }),
    );
    const [team] = useOrgTeamStore.getState().teams;
    expect(team).toEqual({
      id: "team-default",
      name: "General",
      slug: "general",
      isDefault: true,
      joinPolicy: "OPEN",
      orgId: PERSONAL_ORG.id,
      memberCount: 3,
      // A plain fetch leaves the time a string; the store keeps milliseconds.
      lastUsedAt: Date.parse("2026-12-14T11:00:00Z"),
    });
    // Teams are badges/filters now — the provider never auto-selects one.
    expect(useOrgTeamStore.getState().activeTeamID).toBeNull();
  });

  it("leaves teams empty when the teams fetch fails or errors", async () => {
    mockLoggedIn();
    const fetchMock = vi.fn().mockImplementation((url: unknown) => {
      if (isWorkspacesUrl(url)) {
        return Promise.reject(new Error("offline"));
      }
      return Promise.resolve({
        ok: true,
        json: async () => ({ data: [PERSONAL_ORG] }),
      });
    });
    vi.stubGlobal("fetch", fetchMock);

    render(
      <OrgTeamProvider>
        <span>app content</span>
      </OrgTeamProvider>,
    );

    await waitFor(() => {
      expect(useOrgTeamStore.getState().activeOrgID).toBe(PERSONAL_ORG.id);
    });
    expect(useOrgTeamStore.getState().teams).toEqual([]);
  });

  it("leaves teams empty when the teams endpoint responds not-ok", async () => {
    mockLoggedIn();
    const fetchMock = vi.fn().mockImplementation((url: unknown) =>
      Promise.resolve({
        ok: !isWorkspacesUrl(url),
        json: async () => ({ data: [PERSONAL_ORG] }),
      }),
    );
    vi.stubGlobal("fetch", fetchMock);

    render(
      <OrgTeamProvider>
        <span>app content</span>
      </OrgTeamProvider>,
    );

    await waitFor(() => {
      expect(useOrgTeamStore.getState().activeOrgID).toBe(PERSONAL_ORG.id);
    });
    expect(useOrgTeamStore.getState().teams).toEqual([]);
  });

  it("falls back to the first org when the user has no personal org", async () => {
    mockLoggedIn();
    mockOrgsResponse([COMPANY_ORG_API]);

    renderProvider();

    await waitFor(() => {
      expect(useOrgTeamStore.getState().activeOrgID).toBe(COMPANY_ORG.id);
    });
  });

  it("opens the saved organization once the server's list holds it", async () => {
    window.localStorage.setItem("active-org-id", COMPANY_ORG.id);
    mockLoggedIn();
    mockOrgsResponse([COMPANY_ORG_API, PERSONAL_ORG_API]);

    renderProvider();
    // Read only after the list answers.
    expect(useOrgTeamStore.getState().activeOrgID).toBeNull();

    await waitForOrgs();
    expect(useOrgTeamStore.getState().activeOrgID).toBe(COMPANY_ORG.id);
    expect(useOrgTeamStore.getState().switchCount).toBe(0);
  });

  // A cold load's answers: the organizations listed, and the personal lookup
  // naming the one whose plan covers them.
  function mockStartup(orgs: unknown[], coveringOrgID: string | null) {
    const fetchMock = vi.fn().mockImplementation((url: unknown) =>
      Promise.resolve({
        ok: true,
        json: async () => ({
          data:
            url === "/api/proxy/api/orgs/default"
              ? { ...PERSONAL_DEFAULT_API, covering_org_id: coveringOrgID }
              : isWorkspacesUrl(url)
                ? []
                : orgs,
        }),
      }),
    );
    vi.stubGlobal("fetch", fetchMock);
    return fetchMock;
  }

  describe("with somebody else's personal organization in the list too", () => {
    const THEIRS_API = {
      ...PERSONAL_ORG_API,
      id: "org-theirs",
      name: "Priya's organization",
    };

    // The saved organization opens, and the server's answer to which personal
    // organization is the person's own waits for `answer`.
    async function openAcme() {
      window.localStorage.setItem("active-org-id", COMPANY_ORG.id);
      vi.stubEnv("NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS", "true");
      mockLoggedIn();
      const fetchMock = mockStartup(
        [THEIRS_API, PERSONAL_ORG_API, COMPANY_ORG_API],
        null,
      );
      const working = fetchMock.getMockImplementation()!;
      const waiting: ((ok: boolean) => void)[] = [];
      fetchMock.mockImplementation((url: unknown) =>
        url === "/api/proxy/api/orgs/default"
          ? new Promise((resolve) =>
              waiting.push((ok) =>
                resolve(
                  ok
                    ? working(url)
                    : { ok: false, status: 503, json: async () => ({}) },
                ),
              ),
            )
          : working(url),
      );
      render(
        <OrgTeamProvider>
          <AccountMenu userName="Jane" menuItemGroups={[]} />
        </OrgTeamProvider>,
      );
      await waitForOrgs();
      return {
        asks: () => waiting.length,
        answer: (ok: boolean) => act(async () => waiting.at(-1)!(ok)),
      };
    }

    function pressMenuButton() {
      return userEvent.click(screen.getByTestId("profile-popout-menu-trigger"));
    }

    it("asks for it once however often the menu opens while the answer is on its way, and keeps the answer", async () => {
      const { asks, answer } = await openAcme();
      expect(asks()).toBe(0);

      await pressMenuButton();
      await waitFor(() => expect(asks()).toBe(1));
      expect(screen.queryByText("Personal · just you")).toBeNull();
      await pressMenuButton();
      await waitFor(() =>
        expect(screen.queryByTestId("account-menu-popover")).toBeNull(),
      );
      await pressMenuButton();
      await screen.findByTestId("account-menu-popover");
      expect(asks()).toBe(1);

      await answer(true);

      expect(await screen.findByText("Personal · just you")).toBeDefined();
      expect(asks()).toBe(1);
      expect(useOrgTeamStore.getState().activeOrgID).toBe(COMPANY_ORG.id);
      expect(useOrgTeamStore.getState().switchCount).toBe(0);
    });

    it("asks again on a later opening after the server failed to say", async () => {
      const { asks, answer } = await openAcme();
      await pressMenuButton();
      await waitFor(() => expect(asks()).toBe(1));
      await answer(false);
      await waitFor(() => expect(asks()).toBe(2));
      await answer(false);
      await waitFor(() =>
        expect(useOrgTeamStore.getState().missesPersonalOrg).toBe(false),
      );

      await pressMenuButton();
      await waitFor(() =>
        expect(screen.queryByTestId("account-menu-popover")).toBeNull(),
      );
      await pressMenuButton();
      await waitFor(() => expect(asks()).toBe(3));
      await answer(true);

      expect(await screen.findByText("Personal · just you")).toBeDefined();
    });
  });

  it("drops the last account's answer about its own place when another account takes over the tab", async () => {
    vi.stubEnv("NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS", "true");
    mockLoggedIn();
    const fetchMock = mockStartup([PERSONAL_ORG_API, COMPANY_ORG_API], null);
    const working = fetchMock.getMockImplementation()!;
    const waiting: ((org: object) => void)[] = [];
    fetchMock.mockImplementation((url: unknown) =>
      url === "/api/proxy/api/orgs/default"
        ? new Promise((resolve) =>
            waiting.push((org) =>
              resolve({
                ok: true,
                json: async () => ({
                  data: { ...PERSONAL_DEFAULT_API, ...org },
                }),
              }),
            ),
          )
        : working(url),
    );
    const view = render(
      <OrgTeamProvider>
        <span>app content</span>
      </OrgTeamProvider>,
    );
    await waitFor(() => expect(waiting).toHaveLength(1));

    let listAnswers = () => {};
    const held = fetchMock.getMockImplementation()!;
    fetchMock.mockImplementation((url: unknown) =>
      url === "/api/proxy/api/orgs"
        ? new Promise((resolve) => (listAnswers = () => resolve(working(url))))
        : held(url),
    );
    useAuthMock.mockReturnValue({
      isLoggedIn: true,
      user: { id: "user-2" },
      isUserLoading: false,
    });
    view.rerender(
      <OrgTeamProvider>
        <span>app content</span>
      </OrgTeamProvider>,
    );
    await act(async () => waiting[0]({ id: "org-of-user-1" }));
    expect(useOrgTeamStore.getState().personalOrgID).toBeNull();

    await act(async () => listAnswers());
    await waitFor(() => expect(waiting).toHaveLength(2));
    await act(async () => waiting[1]({ id: PERSONAL_ORG.id }));

    await waitFor(() =>
      expect(useOrgTeamStore.getState().personalOrgID).toBe(PERSONAL_ORG.id),
    );
  });

  it("opens the organization whose plan covers them on a device with nothing saved", async () => {
    mockLoggedIn();
    mockStartup([PERSONAL_ORG_API, COMPANY_ORG_API], COMPANY_ORG.id);

    renderProvider();
    await waitForOrgs();

    expect(useOrgTeamStore.getState().activeOrgID).toBe(COMPANY_ORG.id);
    // Saved like any choice, so the next load opens it without asking.
    expect(window.localStorage.getItem("active-org-id")).toBe(COMPANY_ORG.id);
  });

  it("keeps the personal organization saved on this device, though a company's plan covers them", async () => {
    window.localStorage.setItem("active-org-id", PERSONAL_ORG.id);
    mockLoggedIn();
    mockStartup([PERSONAL_ORG_API, COMPANY_ORG_API], COMPANY_ORG.id);

    renderProvider();
    await waitForOrgs();

    expect(useOrgTeamStore.getState().activeOrgID).toBe(PERSONAL_ORG.id);
  });

  it("opens the personal organization when the one said to cover them isn't in their list", async () => {
    mockLoggedIn();
    mockStartup([PERSONAL_ORG_API, COMPANY_ORG_API], "org-left-since");

    renderProvider();
    await waitForOrgs();

    expect(useOrgTeamStore.getState().activeOrgID).toBe(PERSONAL_ORG.id);
  });

  it("opens their own personal organization, as the server names it, though someone else's comes first in their list", async () => {
    const someoneElses = {
      ...PERSONAL_ORG_API,
      id: "org-personal-of-someone-else",
      name: "Someone Else's Org",
      slug: "someone-else",
    };
    mockLoggedIn();
    mockStartup([someoneElses, PERSONAL_ORG_API, COMPANY_ORG_API], null);

    renderProvider();
    await waitForOrgs();

    expect(useOrgTeamStore.getState()).toMatchObject({
      activeOrgID: PERSONAL_ORG.id,
      personalOrgID: PERSONAL_ORG.id,
    });
  });

  it("replaces a stored organization the user can no longer access", async () => {
    window.localStorage.setItem("active-org-id", "org-stale");
    mockLoggedIn();
    mockOrgsResponse([COMPANY_ORG_API, PERSONAL_ORG_API]);

    render(
      <OrgTeamProvider>
        <span>app content</span>
      </OrgTeamProvider>,
    );

    await waitFor(() => {
      expect(useOrgTeamStore.getState().activeOrgID).toBe(PERSONAL_ORG.id);
      expect(useOrgTeamStore.getState().isLoaded).toBe(true);
    });
    expect(window.localStorage.getItem("active-org-id")).toBe(PERSONAL_ORG.id);
  });

  // A read the page makes as it mounts, before any workspace opens, and the
  // organization each fetch of it went out as.
  function renderWithEarlyRead() {
    const readsAs: (string | null)[] = [];
    function Page() {
      useQuery({
        queryKey: ["early-read"],
        queryFn: async () => {
          readsAs.push(getOrgContextHeaders()[ORG_HEADER_NAME] ?? null);
          return readsAs.length;
        },
      });
      return <span>app content</span>;
    }
    const queryClient = getQueryClient();
    onTestFinished(() => queryClient.clear());
    render(
      <OrgTeamProvider>
        <Page />
      </OrgTeamProvider>,
      { queryClient },
    );
    return readsAs;
  }

  function spyOnResets() {
    const resetQueries = vi.spyOn(getQueryClient(), "resetQueries");
    onTestFinished(() => resetQueries.mockRestore());
    return resetQueries;
  }

  // Any reset an organization opening causes runs before its teams load, so
  // once the workspace has loaded the count is final.
  it("refetches what loaded before a saved team organization opened, once, in that organization", async () => {
    window.localStorage.setItem("active-org-id", COMPANY_ORG.id);
    mockLoggedIn();
    mockOrgsResponse([PERSONAL_ORG_API, COMPANY_ORG_API]);
    const resetQueries = spyOnResets();

    const readsAs = renderWithEarlyRead();
    await waitForOrgs();

    expect(resetQueries).toHaveBeenCalledTimes(1);
    await waitFor(() => expect(readsAs).toEqual([null, COMPANY_ORG.id]));
    expect(useOrgTeamStore.getState().switchCount).toBe(0);
  });

  it("refetches nothing when the personal organization opens", async () => {
    mockLoggedIn();
    mockOrgsResponse([COMPANY_ORG_API, PERSONAL_ORG_API]);
    const resetQueries = spyOnResets();

    const readsAs = renderWithEarlyRead();
    await waitForOrgs();

    expect(useOrgTeamStore.getState().activeOrgID).toBe(PERSONAL_ORG.id);
    expect(resetQueries).not.toHaveBeenCalled();
    await waitFor(() => expect(readsAs).toEqual([null]));
  });

  it("drops what loaded in one organization when another opens, and reads it again there", async () => {
    mockLoggedIn();
    mockOrgsResponse([COMPANY_ORG_API, PERSONAL_ORG_API]);
    const readsAs = renderWithEarlyRead();
    await waitForOrgs();
    await waitFor(() => expect(readsAs).toEqual([null]));

    act(() => useOrgTeamStore.getState().setActiveOrg(COMPANY_ORG.id));

    await waitFor(() => expect(readsAs).toEqual([null, COMPANY_ORG.id]));
    expect(useOrgTeamStore.getState().switchCount).toBe(1);
  });

  it("drops what loaded on a team change only once the workspace had loaded", () => {
    mockSessionHydrating();
    useOrgTeamStore.setState({
      activeOrgID: COMPANY_ORG.id,
      activeTeamID: null,
      isLoaded: false,
    });
    const resetQueries = spyOnResets();
    renderProvider();

    act(() => useOrgTeamStore.getState().setActiveTeam("team-a"));
    expect(resetQueries).not.toHaveBeenCalled();

    act(() => useOrgTeamStore.getState().setLoaded(true));
    act(() => useOrgTeamStore.getState().setActiveTeam("team-b"));
    expect(resetQueries).toHaveBeenCalledTimes(1);
  });

  it("still marks the store loaded when the org fetch fails (UI must not hang)", async () => {
    mockLoggedIn();
    server.use(getGetV2ListUserOrganizationsMockHandler401());

    renderProvider();

    await waitForOrgs();
    expect(useOrgTeamStore.getState().orgs).toEqual([]);
    expect(useOrgTeamStore.getState().activeOrgID).toBeNull();
  });

  it("still marks the store loaded when the org fetch throws (network error)", async () => {
    mockLoggedIn();
    server.use(http.get("/api/proxy/api/orgs", () => HttpResponse.error()));

    renderProvider();

    await waitForOrgs();
    expect(useOrgTeamStore.getState().orgs).toEqual([]);
    expect(useOrgTeamStore.getState().activeOrgID).toBeNull();
  });

  it("opens the saved organization when a load that failed is tried again", async () => {
    window.localStorage.setItem("active-org-id", COMPANY_ORG.id);
    mockLoggedIn();
    server.use(http.get("/api/proxy/api/orgs", () => HttpResponse.error()));
    renderProvider();
    await waitForOrgs();
    expect(useOrgTeamStore.getState().activeOrgID).toBeNull();

    mockOrgsResponse([COMPANY_ORG_API, PERSONAL_ORG_API]);
    act(() => useOrgTeamStore.getState().retryLookup());
    expect(useOrgTeamStore.getState().isLoaded).toBe(false);

    await waitForOrgs();
    expect(useOrgTeamStore.getState().activeOrgID).toBe(COMPANY_ORG.id);
  });

  it("keeps the stored org while the session is still hydrating", async () => {
    // Regression: isLoggedIn is transiently false during session
    // hydration. Clearing context then flips activeOrgID to null,
    // which wiped the query cache mid-flight and stranded every
    // in-flight page query in a forever-pending state (e2e: api-keys
    // list spinner never resolved).
    window.localStorage.setItem("active-org-id", PERSONAL_ORG.id);
    useOrgTeamStore.setState({
      activeOrgID: PERSONAL_ORG.id,
      orgs: [PERSONAL_ORG],
      isLoaded: true,
    });
    mockSessionHydrating();
    const requested = mockOrgsResponse([]);

    renderProvider();

    expect(useOrgTeamStore.getState().activeOrgID).toBe(PERSONAL_ORG.id);
    expect(useOrgTeamStore.getState().isLoaded).toBe(true);
    expect(requested).not.toHaveBeenCalled();
  });

  it("clears org/team context on logout", async () => {
    useOrgTeamStore.setState({
      activeOrgID: PERSONAL_ORG.id,
      orgs: [PERSONAL_ORG],
      isLoaded: true,
    });
    mockLoggedOut();
    const requested = mockOrgsResponse([]);

    renderProvider();

    await waitFor(() => {
      expect(useOrgTeamStore.getState().activeOrgID).toBeNull();
    });
    expect(useOrgTeamStore.getState().orgs).toEqual([]);
    expect(useOrgTeamStore.getState().isLoaded).toBe(false);
    expect(requested).not.toHaveBeenCalled();
  });
});

// The org list exactly as GET /api/orgs sends it, read by the real account
// menu: the personal org is not the user's first membership.
describe("the account menu once the org list loads", () => {
  beforeEach(() => {
    process.env.NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS = "true";
  });
  afterEach(() => {
    delete process.env.NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS;
    vi.unstubAllGlobals();
  });
  it("starts in the personal org, and lists the other one with its picture", async () => {
    mockLoggedIn();
    mockOrgsResponse([COMPANY_ORG_API, PERSONAL_ORG_API]);

    render(
      <OrgTeamProvider>
        <AccountMenu
          userName="Jane"
          userEmail="jane@acme.test"
          menuItemGroups={[]}
        />
      </OrgTeamProvider>,
    );
    await waitForOrgs();
    expect(useOrgTeamStore.getState().activeOrgID).toBe(PERSONAL_ORG.id);
    expect(storage.get(Key.ACTIVE_ORG)).toBe(PERSONAL_ORG.id);

    await userEvent.click(screen.getByTestId("profile-popout-menu-trigger"));

    const card = await screen.findByTestId("account-menu-place");
    expect(within(card).getByText("Jane")).toBeDefined();
    expect(within(card).getByText("Personal · just you")).toBeDefined();
    const row = screen.getByText(COMPANY_ORG.name).closest("button")!;
    await waitFor(() =>
      expect(row.querySelector("img")?.getAttribute("src")).toBe(
        COMPANY_ORG.avatarUrl,
      ),
    );
  });
});
