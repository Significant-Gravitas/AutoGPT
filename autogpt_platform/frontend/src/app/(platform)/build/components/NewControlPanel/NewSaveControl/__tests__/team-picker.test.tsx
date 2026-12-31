import { TooltipProvider } from "@/components/atoms/Tooltip/BaseTooltip";
import { server } from "@/mocks/mock-server";
import { useOrgTeamStore } from "@/services/org-team/store";
import { render, screen, waitFor } from "@/tests/integrations/test-utils";
import { http, HttpResponse } from "msw";
import { NuqsTestingAdapter } from "nuqs/adapters/testing";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { useControlPanelStore } from "../../../../stores/controlPanelStore";
import { NewSaveControl } from "../NewSaveControl";

function team(id: string, name: string, isDefault = false) {
  return {
    id,
    name,
    slug: name.toLowerCase(),
    isDefault,
    joinPolicy: "OPEN" as const,
    orgId: "org-1",
  };
}

function renderSaveControl(searchParams: string) {
  return render(
    <NuqsTestingAdapter searchParams={searchParams}>
      <TooltipProvider>
        <NewSaveControl />
      </TooltipProvider>
    </NuqsTestingAdapter>,
  );
}

describe("NewSaveControl's team choice, through its real hook", () => {
  beforeEach(() => {
    // A team organization with teams, so a new workflow gets the choice.
    process.env.NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS = "true";
    useOrgTeamStore.setState({
      activeOrgID: "org-1",
      activeTeamID: null,
      orgs: [
        {
          id: "org-1",
          name: "Acme",
          slug: "acme",
          avatarUrl: null,
          isPersonal: false,
          memberCount: 3,
        },
      ],
      teams: [
        team("team-home", "Acme", true),
        { ...team("team-a", "Growth"), memberCount: 5 },
        { ...team("team-b", "Research"), memberCount: 1 },
      ],
      isLoaded: true,
    });
    useControlPanelStore.setState({ saveControlOpen: true });
  });

  afterEach(() => {
    delete process.env.NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS;
    window.localStorage.clear();
  });

  it("offers no team when saving a workflow that is already saved", async () => {
    renderSaveControl("?flowID=graph-1&flowVersion=1");

    expect(await screen.findByTestId("save-control-name-input")).toBeDefined();
    expect(
      screen.queryByRole("button", { name: "Change the team" }),
    ).toBeNull();
  });

  it("offers the team choice when saving a new workflow", async () => {
    renderSaveControl("");

    expect(
      await screen.findByRole("button", { name: "Change the team" }),
    ).toBeDefined();
  });

  it.each([
    {
      whose: "a team",
      owner_type: "TEAM",
      team_id: "team-a",
      line: "In Growth. Its 5 members can run and change it.",
    },
    {
      whose: "a team of one",
      owner_type: "TEAM",
      team_id: "team-b",
      line: "In Research. You're the only one in it so far.",
    },
    {
      whose: "the company",
      owner_type: "ORG",
      team_id: null,
      line: "For all of Acme. Anyone here can run it. The owner and admins can change it.",
    },
    {
      whose: "the company, which every member may change",
      owner_type: "ORG",
      team_id: null,
      managers: "MEMBERS" as const,
      line: "For all of Acme. Anyone here can run and change it.",
    },
    { whose: "one person", owner_type: "USER", team_id: "team-a", line: null },
  ])(
    "says who can change a saved workflow of $whose",
    async ({ owner_type, team_id, managers, line }) => {
      useOrgTeamStore.setState((state) => ({
        orgs: state.orgs.map((org) => ({
          ...org,
          companyWorkflowManagers: managers,
        })),
      }));
      server.use(
        http.get("*/api/graphs/graph-1", () =>
          HttpResponse.json({
            id: "graph-1",
            version: 1,
            name: "Digest",
            description: "",
            organization_id: "org-1",
            owner_type,
            team_id,
          }),
        ),
      );
      renderSaveControl("?flowID=graph-1&flowVersion=1");

      await waitFor(() =>
        expect(screen.getByLabelText("Name")).toHaveProperty("value", "Digest"),
      );
      const shown = screen.queryByText(/^(In|For all of) .*\.$/);
      expect(shown?.textContent ?? null).toBe(line);
    },
  );
});
