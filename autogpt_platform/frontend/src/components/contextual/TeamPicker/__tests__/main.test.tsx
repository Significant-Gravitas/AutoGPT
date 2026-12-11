import { useOrgTeamStore } from "@/services/org-team/store";
import {
  act,
  fireEvent,
  render,
  screen,
  waitFor,
} from "@/tests/integrations/test-utils";
import { afterEach, beforeEach, describe, expect, it } from "vitest";

import { CreateSurface } from "../helpers";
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
function Harness({ surfaceKey }: { surfaceKey: string }) {
  const { teamId, setTeamId, teamRequestInit } =
    useCreateTeamSelection(surfaceKey);
  const headers = new Headers(teamRequestInit.headers);
  return (
    <>
      <TeamPicker surfaceKey={surfaceKey} value={teamId} onChange={setTeamId} />
      <div data-testid="current">{teamId ?? "org-home"}</div>
      <div data-testid="org-header">{headers.get("X-Org-Id")}</div>
      <div data-testid="team-header">{headers.get("X-Team-Id")}</div>
    </>
  );
}

function currentValue() {
  return screen.getByTestId("current").textContent;
}

function remember(entries: Record<string, string>) {
  window.localStorage.setItem("create-surface-teams", JSON.stringify(entries));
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
    render(<Harness surfaceKey={CreateSurface.BuilderSave} />);

    expect(screen.queryByRole("combobox")).toBeNull();
    expect(currentValue()).toBe("personal-default");
    expect(screen.getByTestId("team-header").textContent).toBe(
      "personal-default",
    );
  });

  it("offers no teams in a personal organization", () => {
    remember({ [`org-1:${CreateSurface.BuilderSave}`]: "team-a" });
    seedTeams([TEAM_A], { isPersonal: true });
    render(<Harness surfaceKey={CreateSurface.BuilderSave} />);

    expect(screen.queryByRole("combobox")).toBeNull();
    expect(currentValue()).toBe("org-home");
    expect(screen.getByTestId("team-header").textContent).toBe("");
  });

  it("renders nothing when the person has no teams", () => {
    seedTeams([]);
    render(<Harness surfaceKey={CreateSurface.BuilderSave} />);

    expect(screen.queryByRole("combobox")).toBeNull();
    expect(currentValue()).toBe("org-home");
  });

  it("defaults to Organization (org-home) when the surface was never used", () => {
    seedTeams([TEAM_A, TEAM_B]);
    render(<Harness surfaceKey={CreateSurface.BuilderSave} />);

    expect(
      screen.getByRole("combobox", { name: "Team" }).textContent,
    ).toContain("Organization");
    expect(currentValue()).toBe("org-home");
    expect(screen.getByTestId("org-header").textContent).toBe("org-1");
    expect(screen.getByTestId("team-header").textContent).toBe("");
  });

  it("lists Organization plus every team as options", async () => {
    seedTeams([TEAM_A, TEAM_B]);
    render(<Harness surfaceKey={CreateSurface.BuilderSave} />);

    fireEvent.click(screen.getByRole("combobox", { name: "Team" }));

    expect(
      await screen.findByRole("option", { name: "Organization" }),
    ).toBeTruthy();
    expect(screen.getByRole("option", { name: "Growth" })).toBeTruthy();
    expect(screen.getByRole("option", { name: "Platform" })).toBeTruthy();
  });

  it("puts new work in the picked team and remembers it for the surface", async () => {
    seedTeams([TEAM_A, TEAM_B]);
    render(<Harness surfaceKey={CreateSurface.BuilderSave} />);

    fireEvent.click(screen.getByRole("combobox", { name: "Team" }));
    fireEvent.click(await screen.findByRole("option", { name: "Platform" }));

    await waitFor(() => expect(currentValue()).toBe("team-b"));
    expect(screen.getByTestId("team-header").textContent).toBe("team-b");
    expect(
      JSON.parse(window.localStorage.getItem("create-surface-teams") ?? "{}"),
    ).toMatchObject({ [`org-1:${CreateSurface.BuilderSave}`]: "team-b" });
  });

  it("seeds the last-used team for that surface on mount", () => {
    remember({ [`org-1:${CreateSurface.LibraryFolder}`]: "team-a" });
    seedTeams([TEAM_A, TEAM_B]);
    render(<Harness surfaceKey={CreateSurface.LibraryFolder} />);

    expect(currentValue()).toBe("team-a");
    expect(
      screen.getByRole("combobox", { name: "Team" }).textContent,
    ).toContain("Growth");
  });

  it("does not leak one surface's last-used team into another", () => {
    remember({ [`org-1:${CreateSurface.LibraryFolder}`]: "team-a" });
    seedTeams([TEAM_A, TEAM_B]);
    render(<Harness surfaceKey={CreateSurface.BuilderSave} />);

    expect(currentValue()).toBe("org-home");
  });

  it("falls back to org-home, and forgets the team, when it no longer exists", async () => {
    remember({ [`org-1:${CreateSurface.BuilderSave}`]: "deleted-team" });
    seedTeams([TEAM_A]);
    render(<Harness surfaceKey={CreateSurface.BuilderSave} />);

    await waitFor(() => expect(currentValue()).toBe("org-home"));
    expect(
      JSON.parse(window.localStorage.getItem("create-surface-teams") ?? "{}"),
    ).toMatchObject({ [`org-1:${CreateSurface.BuilderSave}`]: "org-home" });
  });

  it("does not clamp before the store has loaded", () => {
    remember({ [`org-1:${CreateSurface.BuilderSave}`]: "team-a" });
    useOrgTeamStore.setState({
      activeOrgID: "org-1",
      orgs: [org("org-1")],
      isLoaded: false,
      teams: [],
    });
    render(<Harness surfaceKey={CreateSurface.BuilderSave} />);

    expect(currentValue()).toBe("team-a");
  });

  it("never exposes the previous organization's team during a switch", async () => {
    remember({
      [`org-1:${CreateSurface.BuilderSave}`]: "team-a",
      [`org-2:${CreateSurface.BuilderSave}`]: "team-c",
    });
    seedTeams([TEAM_A]);
    render(<Harness surfaceKey={CreateSurface.BuilderSave} />);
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
});
