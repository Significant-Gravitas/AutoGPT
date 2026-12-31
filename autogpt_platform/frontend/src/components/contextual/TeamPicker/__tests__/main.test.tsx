import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import type { User } from "@/lib/auth/types";
import { server } from "@/mocks/mock-server";
import { useOrgTeamStore, type Team } from "@/services/org-team/store";
import {
  act,
  fireEvent,
  render,
  screen,
  waitFor,
} from "@/tests/integrations/test-utils";
import { QueryClient } from "@tanstack/react-query";
import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { getLastUsedTeam, setLastUsedTeam } from "../helpers";
import { getTeamNoteKey, noteTeamLeft, noteTeamName } from "../leftTeam";
import { TeamActionButton } from "../TeamActionButton";
import { useCreateTeamSelection } from "../useCreateTeamSelection";

const GENERAL = {
  id: "team-general",
  name: "General",
  slug: "general",
  isDefault: true,
  joinPolicy: "open",
  orgId: "org-1",
};
const TEAM_A = {
  id: "team-a",
  name: "Growth",
  slug: "growth",
  isDefault: false,
  joinPolicy: "closed",
  orgId: "org-1",
};
const TEAM_B = {
  id: "team-b",
  name: "Platform",
  slug: "platform",
  isDefault: false,
  joinPolicy: "closed",
  orgId: "org-1",
};

const MY_NOTE = getTeamNoteKey("me", "org-1") ?? "";

function org(id: string, isPersonal = false) {
  return {
    id,
    name: id,
    slug: id,
    avatarUrl: null,
    isPersonal,
    memberCount: 3,
  };
}

function seedTeams(teams: Team[], { isPersonal = false } = {}) {
  useOrgTeamStore.setState({
    activeOrgID: "org-1",
    activeTeamID: null,
    orgs: [org("org-1", isPersonal), org("org-2")],
    teams,
    isLoaded: true,
  });
}

// Harness wiring the picker to the real state hook, mirroring how create
// surfaces consume it.
function Harness({
  destinationOrgId,
  isIncomplete = false,
}: {
  destinationOrgId?: string | null;
  isIncomplete?: boolean;
}) {
  const selection = useCreateTeamSelection(destinationOrgId);
  const { teamId, hasTeams, isReady, teamRequestInit } = selection;
  const headers = new Headers(teamRequestInit.headers);
  return (
    <>
      <TeamActionButton
        action="save"
        selection={selection}
        onClick={() => {}}
        isBusy={false}
        isDisabled={isIncomplete}
      />
      <button onClick={selection.forgetCompanyWide}>Closed</button>
      <div data-testid="has-teams">{String(hasTeams)}</div>
      <div data-testid="ready">{String(isReady)}</div>
      <div data-testid="current">{teamId ?? "org-home"}</div>
      <div data-testid="org-header">{headers.get("X-Org-Id")}</div>
      <div data-testid="team-header">{headers.get("X-Team-Id")}</div>
    </>
  );
}

function renderHarness() {
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  render(<Harness />, { queryClient });
  return { queryClient };
}

// Who is looking, as the organization's members list has them.
function holdRole(role: { is_owner: boolean; is_admin: boolean }) {
  const asked = vi.fn();
  useAuthStore.setState({ user: { id: "me" } as User });
  server.use(
    http.get("*/api/orgs/org-1/members", () => {
      asked();
      return HttpResponse.json([
        { id: "m-1", user_id: "someone", is_owner: true, is_admin: true },
        { id: "m-2", user_id: "me", ...role },
      ]);
    }),
  );
  return asked;
}

function changeTeam() {
  return screen.queryByRole("button", { name: "Change the team" });
}

async function openList() {
  const arrow = changeTeam();
  if (!arrow) throw new Error("no arrow");
  fireEvent.click(arrow);
  return await screen.findAllByRole("radio");
}

async function pick(name: string) {
  const rows = await openList();
  const row = rows.find((r) => r.querySelector("bdi")?.textContent === name);
  if (!row) throw new Error(`no row ${name}`);
  fireEvent.click(row);
}

function currentValue() {
  return screen.getByTestId("current").textContent;
}

beforeEach(() => {
  process.env.NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS = "true";
  useAuthStore.setState({ user: { id: "me" } as User });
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
});

describe("TeamPicker", () => {
  it("keeps a personal organization's default team when organizations are off", () => {
    process.env.NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS = "false";
    seedTeams([{ ...TEAM_A, id: "personal-default", isDefault: true }], {
      isPersonal: true,
    });
    render(<Harness />);

    expect(changeTeam()).toBeNull();
    expect(currentValue()).toBe("personal-default");
    expect(screen.getByTestId("team-header").textContent).toBe(
      "personal-default",
    );
  });

  it("offers no teams in a personal organization", () => {
    setLastUsedTeam("org-1", "team-a");
    seedTeams([TEAM_A], { isPersonal: true });
    render(<Harness />);

    expect(changeTeam()).toBeNull();
    expect(currentValue()).toBe("org-home");
    expect(screen.getByTestId("team-header").textContent).toBe("");
  });

  it("offers and asks nothing in a personal organization with no teams", () => {
    seedTeams([], { isPersonal: true });
    render(<Harness />);

    expect(changeTeam()).toBeNull();
    expect(screen.queryByText("Couldn't load your teams.")).toBeNull();
    expect(screen.getByTestId("ready").textContent).toBe("true");
    expect(currentValue()).toBe("org-home");
  });

  it("starts in General when no team was picked", () => {
    seedTeams([GENERAL, TEAM_A, TEAM_B]);
    render(<Harness />);

    expect(
      screen.getByRole("button", { name: "Save to General" }),
    ).toBeDefined();
    expect(screen.getByTestId("org-header").textContent).toBe("org-1");
    expect(screen.getByTestId("team-header").textContent).toBe("team-general");
  });

  it("starts in General when no team at all was picked before General was the start", () => {
    window.localStorage.setItem(
      "create-surface-teams",
      JSON.stringify({ "org-1:copilot": "org-home" }),
    );
    seedTeams([GENERAL, TEAM_A]);
    render(<Harness />);

    expect(currentValue()).toBe("team-general");
  });

  it.each([
    { role: "the owner", is_owner: true, is_admin: false, offered: true },
    { role: "an admin", is_owner: false, is_admin: true, offered: true },
    { role: "a member", is_owner: false, is_admin: false, offered: false },
  ])(
    "offers $role every team, and the organization's own place: $offered",
    async ({ is_owner, is_admin, offered }) => {
      const members = holdRole({ is_owner, is_admin });
      seedTeams([GENERAL, TEAM_A, TEAM_B]);
      const { queryClient } = renderHarness();
      await waitFor(() => expect(members).toHaveBeenCalled());
      await waitFor(() => expect(queryClient.isFetching()).toBe(0));

      const rows = await openList();
      expect(rows.map((row) => row.querySelector("bdi")?.textContent)).toEqual([
        "General",
        "Growth",
        "Platform",
        ...(offered ? ["org-1"] : []),
      ]);
      if (!offered) return;
      expect(rows[3].textContent).toContain(
        "Company-wide. For all of org-1, not one team.",
      );
    },
  );

  it("uses the organization's own place for this form only", async () => {
    const members = holdRole({ is_owner: true, is_admin: false });
    setLastUsedTeam("org-1", "team-a");
    seedTeams([GENERAL, TEAM_A]);
    const { queryClient } = renderHarness();

    await waitFor(() => expect(members).toHaveBeenCalled());
    await waitFor(() => expect(queryClient.isFetching()).toBe(0));
    await pick("org-1");

    await waitFor(() => expect(currentValue()).toBe("org-home"));
    expect(
      screen.getByText(
        "All 3 members of org-1 can run it. The owner and admins can change it.",
      ),
    ).toBeDefined();
    expect(screen.getByTestId("ready").textContent).toBe("true");
    expect(getLastUsedTeam("org-1")).toBe("team-a");
    fireEvent.click(screen.getByText("Closed"));
    expect(currentValue()).toBe("team-a");
  });

  it("offers every member the organization's own place where its setting does", async () => {
    seedTeams([GENERAL, TEAM_A]);
    useOrgTeamStore.setState({
      orgs: [{ ...org("org-1"), companyWorkflowManagers: "MEMBERS" }],
    });
    renderHarness();

    await pick("org-1");

    expect(
      await screen.findByText("All 3 members of org-1 can run and change it."),
    ).toBeDefined();
  });

  it("puts new work in the picked team and remembers it", async () => {
    seedTeams([GENERAL, TEAM_A, TEAM_B]);
    render(<Harness />);

    await pick("Platform");

    await waitFor(() => expect(currentValue()).toBe("team-b"));
    expect(screen.getByTestId("team-header").textContent).toBe("team-b");
    expect(getLastUsedTeam("org-1")).toBe("team-b");
  });

  it("lets the team be changed while the form isn't complete", async () => {
    seedTeams([GENERAL, TEAM_A]);
    render(<Harness isIncomplete />);

    expect(
      screen.getByRole("button", { name: "Save to General" }),
    ).toHaveProperty("disabled", true);
    await pick("Growth");
    expect(
      await screen.findByRole("button", { name: "Save to Growth" }),
    ).toHaveProperty("disabled", true);
  });

  it("starts from the team picked last", () => {
    setLastUsedTeam("org-1", "team-a");
    seedTeams([GENERAL, TEAM_A, TEAM_B]);
    render(<Harness />);

    expect(currentValue()).toBe("team-a");
    expect(
      screen.getByRole("button", { name: "Save to Growth" }),
    ).toBeDefined();
  });

  it("falls back to General, and forgets the team, when it no longer exists", async () => {
    setLastUsedTeam("org-1", "deleted-team");
    seedTeams([GENERAL, TEAM_A]);
    render(<Harness />);

    await waitFor(() => expect(currentValue()).toBe("team-general"));
    // An effect writes the forgotten choice, after the render shows it.
    await waitFor(() => expect(getLastUsedTeam("org-1")).toBeNull());
  });

  it("offers no teams, and creates in that organization's General, when the work goes to another organization", async () => {
    server.use(
      http.get("*/api/orgs/org-2/workspaces", () =>
        HttpResponse.json([
          { id: "team-c", name: "Ops", is_default: false },
          { id: "team-general-2", name: "General", is_default: true },
        ]),
      ),
    );
    setLastUsedTeam("org-2", "team-c");
    seedTeams([GENERAL, TEAM_A, TEAM_B]);
    render(<Harness destinationOrgId="org-2" />);

    expect(screen.getByTestId("has-teams").textContent).toBe("false");
    expect(changeTeam()).toBeNull();
    expect(screen.getByTestId("ready").textContent).toBe("false");
    await waitFor(() =>
      expect(screen.getByTestId("ready").textContent).toBe("true"),
    );
    expect(screen.getByTestId("org-header").textContent).toBe("org-2");
    expect(screen.getByTestId("team-header").textContent).toBe(
      "team-general-2",
    );
    // That organization's remembered team is kept for when it is active.
    expect(getLastUsedTeam("org-2")).toBe("team-c");
  });

  it("asks again for another organization's teams when they can't be loaded", async () => {
    let status = 500;
    server.use(
      http.get("*/api/orgs/org-2/workspaces", () =>
        HttpResponse.json([{ id: "team-general-2", is_default: true }], {
          status,
        }),
      ),
    );
    seedTeams([GENERAL, TEAM_A]);
    render(<Harness destinationOrgId="org-2" />);

    const retry = await screen.findByRole("button", { name: "Try again" });
    expect(screen.getByTestId("ready").textContent).toBe("false");
    status = 200;
    fireEvent.click(retry);

    await waitFor(() => expect(currentValue()).toBe("team-general-2"));
    expect(screen.getByTestId("ready").textContent).toBe("true");
  });

  it("names no team for work that goes to the person's own organization", () => {
    setLastUsedTeam("org-1", "team-a");
    seedTeams([GENERAL, TEAM_A]);
    render(<Harness destinationOrgId={null} />);

    expect(changeTeam()).toBeNull();
    expect(screen.getByTestId("ready").textContent).toBe("true");
    expect(screen.getByTestId("org-header").textContent).toBe("");
    expect(screen.getByTestId("team-header").textContent).toBe("");
  });

  it("keeps a remembered team when the teams fail to load, and is not ready to create meanwhile", () => {
    setLastUsedTeam("org-1", "team-a");
    // As after a failed team request: the workspace loaded, with no teams.
    seedTeams([]);
    render(<Harness />);

    expect(screen.getByText("Couldn't load your teams.")).toBeDefined();
    expect(screen.getByTestId("ready").textContent).toBe("false");
    // Not the organization's home: the server refuses this one.
    expect(screen.getByTestId("team-header").textContent).toBe(
      "__org_context_loading__",
    );
    expect(getLastUsedTeam("org-1")).toBe("team-a");
  });

  it("does not clamp before the store has loaded", () => {
    setLastUsedTeam("org-1", "team-a");
    useOrgTeamStore.setState({
      activeOrgID: "org-1",
      orgs: [org("org-1")],
      isLoaded: false,
      teams: [],
    });
    render(<Harness />);

    expect(currentValue()).toBe("team-a");
  });

  it("never exposes the previous organization's team during a switch", async () => {
    setLastUsedTeam("org-1", "team-a");
    setLastUsedTeam("org-2", "team-c");
    seedTeams([GENERAL, TEAM_A]);
    render(<Harness />);
    expect(currentValue()).toBe("team-a");

    act(() => useOrgTeamStore.getState().setActiveOrg("org-2"));
    expect(currentValue()).toBe("org-home");

    act(() =>
      useOrgTeamStore.setState({
        teams: [
          { ...GENERAL, id: "team-general-2", orgId: "org-2" },
          { ...TEAM_B, id: "team-c", orgId: "org-2" },
        ],
        isLoaded: true,
      }),
    );
    await waitFor(() => expect(currentValue()).toBe("team-c"));
  });

  it("settles on the new organization's remembered team after a switch", async () => {
    setLastUsedTeam("org-1", "team-a");
    setLastUsedTeam("org-2", "team-c");
    seedTeams([GENERAL, TEAM_A]);
    const { rerender } = render(<Harness />);

    act(() => useOrgTeamStore.getState().setActiveOrg("org-2"));
    act(() =>
      useOrgTeamStore.setState({
        teams: [
          { ...GENERAL, id: "team-general-2", orgId: "org-2" },
          { ...TEAM_B, id: "team-c", orgId: "org-2" },
          { ...TEAM_B, id: "team-d", name: "Ops", orgId: "org-2" },
        ],
        isLoaded: true,
      }),
    );
    await waitFor(() => expect(currentValue()).toBe("team-c"));

    // Settled, the screen keeps its team as it does before any switch: a
    // later write to storage (another tab, say) doesn't change it.
    // Written directly, as another tab does: `setLastUsedTeam` would tell the
    // forms of this one.
    window.localStorage.setItem(
      "create-surface-teams",
      JSON.stringify({ "org-2:copilot": "team-d" }),
    );
    rerender(<Harness />);
    expect(currentValue()).toBe("team-c");
  });
});

describe("a team picked in another tab", () => {
  function pickInAnotherTab(teamId: string) {
    window.localStorage.setItem(
      "create-surface-teams",
      JSON.stringify({ "org-1:copilot": teamId }),
    );
  }

  it("can be picked here too", async () => {
    setLastUsedTeam("org-1", "team-a");
    seedTeams([GENERAL, TEAM_A, TEAM_B]);
    render(<Harness />);
    pickInAnotherTab("team-b");
    expect(currentValue()).toBe("team-a");

    await pick("Platform");

    await waitFor(() => expect(currentValue()).toBe("team-b"));
  });

  it("stays remembered when the team shown here goes away", async () => {
    setLastUsedTeam("org-1", "team-a");
    seedTeams([GENERAL, TEAM_A, TEAM_B]);
    render(<Harness />);
    pickInAnotherTab("team-b");

    act(() => useOrgTeamStore.getState().setTeams([GENERAL, TEAM_B]));

    await waitFor(() => expect(currentValue()).toBe("team-general"));
    expect(getLastUsedTeam("org-1")).toBe("team-b");
  });
});

describe("the line under the button", () => {
  function showIn(name: string, memberCount: number) {
    setLastUsedTeam("org-1", "team-a");
    seedTeams([GENERAL, { ...TEAM_A, name, memberCount }]);
    render(<Harness />);
  }

  it.each([
    ["Design", 5, "The 5 members of Design can run and change it."],
    [
      "Design",
      1,
      "You're the only one in Design so far. Everyone who joins can run and change it.",
    ],
    [
      "Customer onboarding and renewals, Europe",
      1,
      "Customer onboarding and renewals, Europe: you're the only one in it so far.",
    ],
    [
      "Customer onboarding and renewals, Europe",
      9,
      "Customer onboarding and renewals, Europe: its 9 members can run and change it.",
    ],
  ])("says who gets what goes to %s with %i", (name, count, line) => {
    showIn(name, count);
    expect(screen.getByText(line)).toBeDefined();
  });

  it.each([
    { managers: "ADMINS" as const, may: "can run it." },
    { managers: "MEMBERS" as const, may: "can run and change it." },
  ])(
    "says who gets what is for a company of one, with $managers",
    async ({ managers, may }) => {
      const members = holdRole({ is_owner: true, is_admin: false });
      seedTeams([GENERAL]);
      useOrgTeamStore.setState({
        orgs: [
          {
            ...org("org-1"),
            memberCount: 1,
            companyWorkflowManagers: managers,
          },
        ],
      });
      const { queryClient } = renderHarness();
      await waitFor(() => expect(members).toHaveBeenCalled());
      await waitFor(() => expect(queryClient.isFetching()).toBe(0));
      await pick("org-1");

      expect(
        await screen.findByText(
          `You're the only one at org-1 so far. Everyone who joins ${may}`,
        ),
      ).toBeDefined();
    },
  );

  it("says once that the person has left the team", async () => {
    setLastUsedTeam("org-1", "team-a");
    seedTeams([GENERAL, TEAM_A]);
    const { unmount } = render(<Harness />);
    act(() => useOrgTeamStore.getState().setTeams([GENERAL]));

    expect(
      await screen.findByText(
        "You are no longer in Growth, so this goes to General.",
      ),
    ).toBeDefined();
    unmount();
    render(<Harness />);
    expect(
      screen.getByText("Everyone in General can run and change it."),
    ).toBeDefined();
  });

  it("says so in the first form that opens after the person left, not in one nobody saw", async () => {
    function Unseen() {
      useCreateTeamSelection();
      return null;
    }
    setLastUsedTeam("org-1", "team-a");
    seedTeams([GENERAL, TEAM_A]);
    const { unmount } = render(<Unseen />);
    act(() => useOrgTeamStore.getState().setTeams([GENERAL]));
    await waitFor(() => expect(getLastUsedTeam("org-1")).toBeNull());
    unmount();

    render(<Harness />);
    expect(screen.getByText(/^You are no longer in Growth/)).toBeDefined();
  });

  it("says so when the organization is known only after the form is there", async () => {
    noteTeamName(MY_NOTE, "team-a", "Growth");
    noteTeamLeft(MY_NOTE, "team-a");
    render(<Harness />);
    act(() => seedTeams([GENERAL]));

    expect(
      await screen.findByText(/^You are no longer in Growth/),
    ).toBeDefined();
  });

  it("says so when the person is known only after the form is there", async () => {
    noteTeamName(MY_NOTE, "team-a", "Growth");
    noteTeamLeft(MY_NOTE, "team-a");
    useAuthStore.setState({ user: null });
    seedTeams([GENERAL]);
    render(<Harness />);
    expect(screen.queryByText(/^You are no longer/)).toBeNull();
    act(() => useAuthStore.setState({ user: { id: "me" } as User }));

    expect(
      await screen.findByText(/^You are no longer in Growth/),
    ).toBeDefined();
  });

  it("says so of the team another tab picked while this one was loading", async () => {
    setLastUsedTeam("org-1", "team-a");
    seedTeams([]);
    useOrgTeamStore.setState({ isLoaded: false });
    const { unmount } = render(<Harness />);
    window.localStorage.setItem(
      "create-surface-teams",
      JSON.stringify({ "org-1:copilot": "team-b" }),
    );
    noteTeamName(MY_NOTE, "team-b", "Platform");
    act(() => seedTeams([GENERAL, TEAM_A, TEAM_B]));
    unmount();

    seedTeams([GENERAL, TEAM_A]);
    render(<Harness />);
    expect(
      await screen.findByText(/^You are no longer in Platform/),
    ).toBeDefined();
  });

  it("says nothing of a team somebody else on this computer left", async () => {
    noteTeamName(MY_NOTE, "team-a", "Growth");
    noteTeamLeft(MY_NOTE, "team-a");
    useAuthStore.setState({ user: { id: "somebody-else" } as User });
    seedTeams([GENERAL]);
    render(<Harness />);

    expect(
      await screen.findByText("Everyone in General can run and change it."),
    ).toBeDefined();
  });

  it("follows to another organization's own note", async () => {
    noteTeamName(MY_NOTE, "team-a", "Growth");
    noteTeamLeft(MY_NOTE, "team-a");
    seedTeams([{ ...GENERAL, id: "team-general-2", orgId: "org-2" }]);
    useOrgTeamStore.setState({ activeOrgID: "org-2" });
    render(<Harness />);
    expect(screen.queryByText(/^You are no longer/)).toBeNull();

    act(() => seedTeams([GENERAL]));
    expect(
      await screen.findByText(/^You are no longer in Growth/),
    ).toBeDefined();
  });

  it("says so when another tab saw it first, while this one was loading", async () => {
    setLastUsedTeam("org-1", "team-a");
    noteTeamName(MY_NOTE, "team-a", "Growth");
    seedTeams([]);
    useOrgTeamStore.setState({ isLoaded: false });
    render(<Harness />);
    noteTeamLeft(MY_NOTE, "team-a");
    window.localStorage.setItem(
      "create-surface-teams",
      JSON.stringify({ "org-1:copilot": "org-home" }),
    );
    act(() => seedTeams([GENERAL]));

    expect(
      await screen.findByText(/^You are no longer in Growth/),
    ).toBeDefined();
  });

  it("asks again for the teams when the list is there without General", async () => {
    seedTeams([TEAM_A]);
    render(<Harness />);

    expect(await screen.findByText("Couldn't load your teams.")).toBeDefined();
    expect(
      screen.getByRole("button", { name: "Save workflow" }),
    ).toHaveProperty("disabled", true);
    const retries = useOrgTeamStore.getState().teamRetries;
    fireEvent.click(screen.getByRole("button", { name: "Try again" }));
    expect(useOrgTeamStore.getState().teamRetries).toBe(retries + 1);
  });

  it("says nothing of a team left once another is picked", async () => {
    setLastUsedTeam("org-1", "team-a");
    seedTeams([GENERAL, TEAM_A, TEAM_B]);
    render(<Harness />);
    act(() => useOrgTeamStore.getState().setTeams([GENERAL, TEAM_B]));
    await screen.findByText(/^You are no longer in Growth/);

    await pick("Platform");
    expect(screen.queryByText(/^You are no longer/)).toBeNull();
    await pick("General");
    expect(screen.queryByText(/^You are no longer/)).toBeNull();
  });
});

it("shows the verb alone, and is off, while the teams load", () => {
  useOrgTeamStore.setState({
    activeOrgID: "org-1",
    orgs: [org("org-1")],
    isLoaded: false,
    teams: [],
  });
  render(<Harness />);

  expect(screen.getByRole("button", { name: "Save workflow" })).toHaveProperty(
    "disabled",
    true,
  );
  expect(changeTeam()).toBeNull();
});
