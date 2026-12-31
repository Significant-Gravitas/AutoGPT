import type { LibraryAgent } from "@/app/api/__generated__/models/libraryAgent";
import { AgentActionsDropdown } from "@/app/(platform)/library/agents/[id]/components/NewAgentLibraryView/components/selected-views/AgentActionsDropdown";
import { useOrgTeamStore } from "@/services/org-team/store";
import { fireEvent, render, screen } from "@/tests/integrations/test-utils";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { AgentCardMenu } from "./AgentCardMenu";

vi.mock("../../MoveToFolderDialog/MoveToFolderDialog", () => ({
  MoveToFolderDialog: () => null,
}));

const agent = {
  id: "library-agent-1",
  graph_id: "graph-1",
  graph_version: 1,
  name: "Personal agent",
  can_access_graph: true,
  organization_id: "org-1",
  team_id: "default-team",
} as LibraryAgent;

const TEAM_ORG = {
  id: "org-1",
  name: "Acme",
  slug: "acme",
  avatarUrl: null,
  isPersonal: false,
  memberCount: 3,
};
const DEFAULT_TEAM = {
  id: "default-team",
  orgId: "org-1",
  name: "Everyone",
  slug: "everyone",
  isDefault: true,
  joinPolicy: "open",
};
const GROWTH_TEAM = {
  id: "team-a",
  orgId: "org-1",
  name: "Growth",
  slug: "growth",
  isDefault: false,
  joinPolicy: "closed",
};

function seed({
  isPersonal = false,
  teams = [DEFAULT_TEAM, GROWTH_TEAM],
} = {}) {
  useOrgTeamStore.setState({
    activeOrgID: "org-1",
    activeTeamID: "default-team",
    isLoaded: true,
    orgs: [{ ...TEAM_ORG, isPersonal }],
    teams,
  });
}

function openMenu() {
  fireEvent.pointerDown(screen.getByRole("button", { name: "More actions" }), {
    button: 0,
  });
}

beforeEach(() => seed());

afterEach(() => vi.unstubAllEnvs());

describe.each([
  ["library card", AgentCardMenu],
  ["agent details", AgentActionsDropdown],
] as const)("%s sharing entry", (_name, Menu) => {
  it("keeps personal actions and hides sharing for a member with teams when disabled", async () => {
    vi.stubEnv("NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS", "false");
    render(<Menu agent={agent} />);
    fireEvent.pointerDown(
      screen.getByRole("button", { name: "More actions" }),
      {
        button: 0,
      },
    );

    expect(
      await screen.findByRole("menuitem", { name: "Edit workflow" }),
    ).toBeDefined();
    expect(
      screen.getByRole("menuitem", { name: "Delete workflow" }),
    ).toBeDefined();
    expect(
      screen.queryByRole("menuitem", { name: "Share with a team" }),
    ).toBeNull();
    expect(screen.queryByTestId("share-agent-dialog")).toBeNull();
  });

  it("offers sharing with a team in a team organization", async () => {
    vi.stubEnv("NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS", "true");
    render(<Menu agent={agent} />);
    openMenu();

    expect(
      await screen.findByRole("menuitem", { name: "Share with a team" }),
    ).toBeDefined();
  });

  it.each([
    {
      who: "somebody who may not change it",
      label: "Look inside",
      canShare: false,
    },
    { who: "an admin", canDelete: true, label: "Edit workflow" },
    {
      who: "a member where everybody may change it",
      managers: "MEMBERS" as const,
      label: "Edit workflow",
    },
    {
      who: "a member, of a team's own workflow",
      ownerType: "TEAM" as const,
      label: "Edit workflow",
    },
  ])(
    "offers $label on a company-wide workflow to $who",
    async ({
      canDelete = false,
      managers,
      ownerType = "ORG",
      label,
      canShare = true,
    }) => {
      vi.stubEnv("NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS", "true");
      useOrgTeamStore.setState({
        orgs: [{ ...TEAM_ORG, companyWorkflowManagers: managers }],
      });
      render(
        <Menu
          agent={{
            ...agent,
            owner_type: ownerType as LibraryAgent["owner_type"],
            team_id: ownerType === "ORG" ? null : "team-a",
            can_delete: canDelete,
          }}
        />,
      );
      openMenu();

      expect(
        await screen.findByRole("menuitem", { name: label }),
      ).toBeDefined();
      expect(
        screen.queryByRole("menuitem", { name: "Delete workflow" }) !== null,
      ).toBe(canDelete);
      expect(
        screen.queryByRole("menuitem", { name: "Share with a team" }) !== null,
      ).toBe(canShare);
    },
  );

  it.each([
    ["in a personal workspace", { isPersonal: true }],
    ["before the organization's teams load", { teams: [] }],
  ])("offers no sharing %s", async (_case, scope) => {
    vi.stubEnv("NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS", "true");
    seed(scope);
    render(<Menu agent={agent} />);
    openMenu();

    expect(
      await screen.findByRole("menuitem", { name: "Edit workflow" }),
    ).toBeDefined();
    expect(
      screen.queryByRole("menuitem", { name: "Share with a team" }),
    ).toBeNull();
  });
});
