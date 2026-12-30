import { useOrgTeamStore } from "@/services/org-team/store";
import {
  act,
  fireEvent,
  render,
  screen,
  waitFor,
} from "@/tests/integrations/test-utils";
import { afterEach, beforeEach, describe, expect, it } from "vitest";

import { getLastUsedTeam, setLastUsedTeam } from "../helpers";
import { TeamPicker } from "../TeamPicker";
import { useCreateTeamSelection } from "../useCreateTeamSelection";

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

function seedTeams(teams: (typeof TEAM_A)[], { isPersonal = false } = {}) {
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
function Harness({ destinationOrgId }: { destinationOrgId?: string }) {
  const { teamId, setTeamId, hasTeams, teamsFailed, isReady, teamRequestInit } =
    useCreateTeamSelection(destinationOrgId);
  const headers = new Headers(teamRequestInit.headers);
  return (
    <>
      <TeamPicker
        hasTeams={hasTeams}
        teamsFailed={teamsFailed}
        value={teamId}
        onChange={setTeamId}
      />
      <div data-testid="has-teams">{String(hasTeams)}</div>
      <div data-testid="ready">{String(isReady)}</div>
      <div data-testid="current">{teamId ?? "org-home"}</div>
      <div data-testid="org-header">{headers.get("X-Org-Id")}</div>
      <div data-testid="team-header">{headers.get("X-Team-Id")}</div>
    </>
  );
}

function currentValue() {
  return screen.getByTestId("current").textContent;
}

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
});

describe("TeamPicker", () => {
  it("keeps a personal organization's default team when organizations are off", () => {
    process.env.NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS = "false";
    seedTeams([{ ...TEAM_A, id: "personal-default", isDefault: true }], {
      isPersonal: true,
    });
    render(<Harness />);

    expect(screen.queryByRole("combobox")).toBeNull();
    expect(currentValue()).toBe("personal-default");
    expect(screen.getByTestId("team-header").textContent).toBe(
      "personal-default",
    );
  });

  it("offers no teams in a personal organization", () => {
    setLastUsedTeam("org-1", "team-a");
    seedTeams([TEAM_A], { isPersonal: true });
    render(<Harness />);

    expect(screen.queryByRole("combobox")).toBeNull();
    expect(currentValue()).toBe("org-home");
    expect(screen.getByTestId("team-header").textContent).toBe("");
  });

  it("offers and asks nothing in a personal organization with no teams", () => {
    seedTeams([], { isPersonal: true });
    render(<Harness />);

    expect(screen.queryByRole("combobox")).toBeNull();
    expect(screen.queryByText("We couldn't load your teams.")).toBeNull();
    expect(screen.getByTestId("ready").textContent).toBe("true");
    expect(currentValue()).toBe("org-home");
  });

  it("defaults to Organization (org-home) when no team was picked", () => {
    seedTeams([TEAM_A, TEAM_B]);
    render(<Harness />);

    expect(
      screen.getByRole("combobox", { name: "Team" }).textContent,
    ).toContain("Organization");
    expect(currentValue()).toBe("org-home");
    expect(screen.getByTestId("org-header").textContent).toBe("org-1");
    expect(screen.getByTestId("team-header").textContent).toBe("");
  });

  it("lists Organization plus every team as options", async () => {
    seedTeams([TEAM_A, TEAM_B]);
    render(<Harness />);

    fireEvent.click(screen.getByRole("combobox", { name: "Team" }));

    expect(
      await screen.findByRole("option", { name: "Organization" }),
    ).toBeTruthy();
    expect(screen.getByRole("option", { name: "Growth" })).toBeTruthy();
    expect(screen.getByRole("option", { name: "Platform" })).toBeTruthy();
  });

  it("puts new work in the picked team and remembers it", async () => {
    seedTeams([TEAM_A, TEAM_B]);
    render(<Harness />);

    fireEvent.click(screen.getByRole("combobox", { name: "Team" }));
    fireEvent.click(await screen.findByRole("option", { name: "Platform" }));

    await waitFor(() => expect(currentValue()).toBe("team-b"));
    expect(screen.getByTestId("team-header").textContent).toBe("team-b");
    expect(getLastUsedTeam("org-1")).toBe("team-b");
  });

  it("starts from the team picked last", () => {
    setLastUsedTeam("org-1", "team-a");
    seedTeams([TEAM_A, TEAM_B]);
    render(<Harness />);

    expect(currentValue()).toBe("team-a");
    expect(
      screen.getByRole("combobox", { name: "Team" }).textContent,
    ).toContain("Growth");
  });

  it("falls back to org-home, and forgets the team, when it no longer exists", async () => {
    setLastUsedTeam("org-1", "deleted-team");
    seedTeams([TEAM_A]);
    render(<Harness />);

    await waitFor(() => expect(currentValue()).toBe("org-home"));
    // An effect writes the forgotten choice, after the render shows it.
    await waitFor(() => expect(getLastUsedTeam("org-1")).toBeNull());
  });

  it("offers no teams, and creates in that organization's home, when the work goes to another organization", () => {
    setLastUsedTeam("org-2", "team-c");
    seedTeams([TEAM_A, TEAM_B]);
    render(<Harness destinationOrgId="org-2" />);

    expect(screen.getByTestId("has-teams").textContent).toBe("false");
    // The picker itself stays hidden, though the active organization has
    // teams: the harness renders it with no check of its own.
    expect(screen.queryByRole("combobox")).toBeNull();
    expect(currentValue()).toBe("org-home");
    expect(screen.getByTestId("org-header").textContent).toBe("org-2");
    expect(screen.getByTestId("team-header").textContent).toBe("");
    // That organization's remembered team is kept for when it is active.
    expect(getLastUsedTeam("org-2")).toBe("team-c");
  });

  it("keeps a remembered team when the teams fail to load, and is not ready to create meanwhile", () => {
    setLastUsedTeam("org-1", "team-a");
    // As after a failed team request: the workspace loaded, with no teams.
    seedTeams([]);
    render(<Harness />);

    expect(screen.getByText("We couldn't load your teams.")).toBeDefined();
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
    seedTeams([TEAM_A]);
    render(<Harness />);
    expect(currentValue()).toBe("team-a");

    act(() => useOrgTeamStore.getState().setActiveOrg("org-2"));
    expect(currentValue()).toBe("org-home");

    act(() =>
      useOrgTeamStore.setState({
        teams: [{ ...TEAM_B, id: "team-c", orgId: "org-2" }],
        isLoaded: true,
      }),
    );
    await waitFor(() => expect(currentValue()).toBe("team-c"));
  });

  it("settles on the new organization's remembered team after a switch", async () => {
    setLastUsedTeam("org-1", "team-a");
    setLastUsedTeam("org-2", "team-c");
    seedTeams([TEAM_A]);
    const { rerender } = render(<Harness />);

    act(() => useOrgTeamStore.getState().setActiveOrg("org-2"));
    act(() =>
      useOrgTeamStore.setState({
        teams: [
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
    seedTeams([TEAM_A, TEAM_B]);
    render(<Harness />);
    pickInAnotherTab("team-b");
    expect(currentValue()).toBe("team-a");

    fireEvent.click(screen.getByRole("combobox", { name: "Team" }));
    fireEvent.click(await screen.findByRole("option", { name: "Platform" }));

    await waitFor(() => expect(currentValue()).toBe("team-b"));
  });

  it("stays remembered when the team shown here goes away", async () => {
    setLastUsedTeam("org-1", "team-a");
    seedTeams([TEAM_A, TEAM_B]);
    render(<Harness />);
    pickInAnotherTab("team-b");

    act(() => useOrgTeamStore.getState().setTeams([TEAM_B]));

    await waitFor(() => expect(currentValue()).toBe("org-home"));
    expect(getLastUsedTeam("org-1")).toBe("team-b");
  });
});

describe("TeamPicker on its own", () => {
  it("renders nothing unless its screen offers a team, whatever the organization holds", () => {
    seedTeams([TEAM_A, TEAM_B]);
    const { rerender } = render(
      <TeamPicker
        hasTeams={false}
        teamsFailed={false}
        value={null}
        onChange={() => {}}
      />,
    );

    expect(screen.queryByRole("combobox")).toBeNull();

    rerender(
      <TeamPicker
        hasTeams
        teamsFailed={false}
        value={null}
        onChange={() => {}}
      />,
    );
    expect(screen.getByRole("combobox", { name: "Team" })).toBeDefined();
  });
});
