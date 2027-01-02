import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import {
  afterEach,
  beforeEach,
  describe,
  expect,
  it,
  onTestFinished,
  vi,
} from "vitest";

import { getGetV2ListWorkspacesMockHandler } from "@/app/api/__generated__/endpoints/orgs/orgs.msw";
import { Toaster } from "@/components/molecules/Toast/toaster";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import { ImpersonationState } from "@/lib/impersonation";
import { getQueryClient } from "@/lib/react-query/queryClient";
import { server } from "@/mocks/mock-server";
import { FeatureFlagProvider } from "@/services/feature-flags/feature-flag-provider";
import { useOrgTeamStore } from "@/services/org-team/store";
import { tabTitle } from "@/tests/integrations/tab-title";
import { act, render, screen, waitFor } from "@/tests/integrations/test-utils";

import OrganizationSettingsPage from "../../settings/organization/page";
import { serveTeam } from "../[teamId]/__tests__/place";
import TeamPlacePage from "../[teamId]/page";
import TeamExpertPage from "../[teamId]/experts/[expertId]/page";
import AllTeamsPage from "../page";
import { DESIGN, GENERAL, openCompany } from "./fixtures";

const ADDRESS = "/teams/team-design?tab=members";

vi.mock("next/navigation", async (importOriginal) => ({
  ...(await importOriginal<typeof import("next/navigation")>()),
  useParams: () => ({ teamId: "team-design", expertId: "expert-maria" }),
  useRouter: () => ({ push: vi.fn(), replace: vi.fn(), prefetch: vi.fn() }),
  usePathname: () => "/teams/team-design",
  useSearchParams: () => new URLSearchParams("tab=members"),
}));

const TEAMS = "Teams are part of organizations";
const SETTINGS = "Organizations aren't switched on for this account";
const PAGES = [
  { address: "/teams", Page: AllTeamsPage, title: TEAMS },
  { address: "/teams/[teamId]", Page: TeamPlacePage, title: TEAMS },
  {
    address: "/teams/[teamId]/experts/[expertId]",
    Page: TeamExpertPage,
    title: TEAMS,
  },
  {
    address: "/settings/organization",
    Page: OrganizationSettingsPage,
    title: SETTINGS,
  },
];
const NOT_LOADED = "Couldn't load your organizations.";

const realLocation = Object.getOwnPropertyDescriptor(window, "location")!;
let asked: string[];

function flagsAnswer(isOn: boolean) {
  return HttpResponse.json({
    flags: { "show-org-settings": isOn, SHOW_ORG_SETTINGS: isOn },
    configured: true,
  });
}

/** What the page asks for, not the flags and the onboarding that the app around
 *  it reads on every page. */
function note({ request }: { request: Request }) {
  const { pathname } = new URL(request.url);
  if (!/\/api\/(feature-flags|onboarding)/.test(pathname)) asked.push(pathname);
}

function open(Page: () => React.ReactNode) {
  return render(
    <FeatureFlagProvider>
      <Page />
      <Toaster />
    </FeatureFlagProvider>,
    { queryClient: getQueryClient() },
  );
}

beforeEach(() => {
  asked = [];
  vi.stubEnv("NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS", "");
  vi.stubEnv("NEXT_PUBLIC_PW_TEST", "false");
  useAuthStore.setState({
    user: {
      id: "user-mei",
      email: "mei@example.com",
      role: "authenticated",
      user_metadata: {},
    },
    isUserLoading: false,
    hasLoadedUser: true,
  });
  // Their own place is open, as the provider leaves it.
  openCompany(true);
  server.use(http.get("*/api/feature-flags", () => flagsAnswer(false)));
  server.events.on("request:start", note);
});

afterEach(() => {
  server.events.removeListener("request:start", note);
  Object.defineProperty(window, "location", realLocation);
  vi.useRealTimers();
  vi.unstubAllEnvs();
  vi.restoreAllMocks();
  getQueryClient().clear();
  useAuthStore.setState({ user: null, hasLoadedUser: false });
});

describe.each(PAGES)(
  "$address for an account without organizations",
  ({ Page, title }) => {
    it("says why it can't open, and how it would", async () => {
      open(Page);

      expect(
        await screen.findByRole("heading", { level: 1, name: title }),
      ).toBeDefined();
      expect(
        screen.getByText(
          /If a colleague sent you the link, ask them to invite you to their(s| organization)\.$/,
        ),
      ).toBeDefined();
      expect(
        screen.getByRole("link", { name: "Go to Home" }).getAttribute("href"),
      ).toBe("/home");
      expect(screen.getByText("Signed in as mei@example.com.")).toBeDefined();
      expect(asked).toEqual([]);
    });

    it("doesn't say so while nobody knows, and finds out with another try", async () => {
      vi.useFakeTimers({ shouldAdvanceTime: true });
      const user = userEvent.setup({
        advanceTimers: (ms) => vi.advanceTimersByTime(ms),
      });
      let isDown = true;
      let flagReads = 0;
      server.use(
        http.get("*/api/feature-flags", () => {
          flagReads += 1;
          return isDown
            ? HttpResponse.json({ detail: "error" }, { status: 503 })
            : flagsAnswer(false);
        }),
      );
      open(Page);
      // Longer than a page waits for the answer.
      await act(() => vi.advanceTimersByTimeAsync(6_000));

      expect(await screen.findByText(NOT_LOADED)).toBeDefined();
      expect(screen.queryByText(title)).toBeNull();

      // The app asks again on its own too (UNANSWERED_RETRY_MS in the flags'
      // backends/server.ts): after its second round of tries the next one is
      // some seconds away.
      await act(() => vi.advanceTimersByTimeAsync(16_000));
      const readsBefore = flagReads;
      isDown = false;
      await user.click(screen.getByRole("button", { name: "Try Again" }));
      await waitFor(() => expect(flagReads).toBeGreaterThan(readsBefore));
      expect(
        await screen.findByRole("heading", { level: 1, name: title }),
      ).toBeDefined();
      expect(screen.queryByText(NOT_LOADED)).toBeNull();
    });

    it("names nobody, and offers no sign-out, while staff act as somebody else", async () => {
      vi.spyOn(ImpersonationState, "get").mockReturnValue("user-mei");
      open(Page);

      await screen.findByRole("heading", { level: 1, name: title });
      expect(screen.getByRole("link", { name: "Go to Home" })).toBeDefined();
      expect(screen.queryByText(/Signed in as|@example\.com/)).toBeNull();
      expect(screen.queryByRole("button", { name: /Sign out/ })).toBeNull();
    });
  },
);

it("asks anew with another try while the first request still hangs", async () => {
  vi.useFakeTimers({ shouldAdvanceTime: true });
  const user = userEvent.setup({
    advanceTimers: (ms) => vi.advanceTimersByTime(ms),
  });
  let flagReads = 0;
  let letGo = () => {};
  const hanging = new Promise<void>((resolve) => (letGo = resolve));
  onTestFinished(() => letGo());
  server.use(
    http.get("*/api/feature-flags", async () => {
      flagReads += 1;
      if (flagReads === 1) await hanging;
      return flagsAnswer(false);
    }),
  );
  open(AllTeamsPage);
  await act(() => vi.advanceTimersByTimeAsync(6_000));
  expect(await screen.findByText(NOT_LOADED)).toBeDefined();
  expect(flagReads).toBe(1);

  await user.click(screen.getByRole("button", { name: "Try Again" }));
  expect(await screen.findByText(TEAMS)).toBeDefined();
  expect(flagReads).toBe(2);
});

it.each([
  ["All teams", AllTeamsPage],
  ["a team", TeamPlacePage],
  ["a team's expert", TeamExpertPage],
])("names the tab of %s", async (_, Page) => {
  open(Page);
  await screen.findByText(TEAMS);
  expect(tabTitle()).toBe("Teams – AutoGPT Platform");
});

it("opens once an invitation has switched organizations on", async () => {
  open(AllTeamsPage);
  await screen.findByText(TEAMS);

  serveTeam();
  server.use(
    http.get("*/api/feature-flags", () => flagsAnswer(true)),
    getGetV2ListWorkspacesMockHandler([GENERAL, DESIGN]),
  );
  act(() => openCompany());
  await act(() => getQueryClient().invalidateQueries());

  expect(
    await screen.findByRole("region", { name: "Your teams" }),
  ).toBeDefined();
  expect(screen.queryByText(TEAMS)).toBeNull();
});

describe("Not you? Sign out", () => {
  function onAddress() {
    const [pathname, search] = ADDRESS.split("?");
    Object.defineProperty(window, "location", {
      configurable: true,
      value: { href: ADDRESS, pathname, search: `?${search}`, reload: vi.fn() },
    });
  }

  it("signs out, and signing in comes back to the same address", async () => {
    const logOut = vi.fn(() => Promise.resolve());
    useAuthStore.setState({ logOut });
    open(TeamPlacePage);
    const signOut = await screen.findByRole("button", {
      name: "Not you? Sign out",
    });
    onAddress();
    await userEvent.click(signOut);

    await waitFor(() =>
      expect(window.location.href).toBe(
        `/login?next=${encodeURIComponent(ADDRESS)}`,
      ),
    );
    expect(logOut).toHaveBeenCalledOnce();
  });

  it.each(PAGES)(
    "reports no failure on $address while the sign-in page is on its way",
    async ({ Page }) => {
      vi.useFakeTimers({ shouldAdvanceTime: true });
      const user = userEvent.setup({
        advanceTimers: (ms) => vi.advanceTimersByTime(ms),
      });
      useAuthStore.setState({
        logOut: async () => {
          getQueryClient().clear();
          useAuthStore.setState({ user: null, hasLoadedUser: false });
        },
      });
      open(Page);
      const signOut = await screen.findByRole("button", {
        name: "Not you? Sign out",
      });
      // Longer than a page waits for the flags.
      await act(() => vi.advanceTimersByTimeAsync(6_000));
      onAddress();
      await user.click(signOut);

      await waitFor(() => expect(window.location.href).toMatch(/^\/login/));
      expect(screen.queryByText(NOT_LOADED)).toBeNull();
      expect(screen.queryByRole("button", { name: "Try Again" })).toBeNull();
    },
  );

  it("stays, and says so, when the sign-out doesn't reach the server", async () => {
    useAuthStore.setState({ logOut: () => Promise.reject(new Error("down")) });
    open(TeamPlacePage);
    const signOut = await screen.findByRole("button", {
      name: "Not you? Sign out",
    });
    onAddress();
    await userEvent.click(signOut);

    expect(await screen.findByText("Couldn't sign you out")).toBeDefined();
    expect(window.location.href).toBe(ADDRESS);
    expect(signOut.hasAttribute("disabled")).toBe(false);
    expect(useOrgTeamStore.getState().isLoaded).toBe(true);
  });
});
