import { getPostV2ForkLibraryAgentMockHandler } from "@/app/api/__generated__/endpoints/library/library.msw";
import type { LibraryAgent } from "@/app/api/__generated__/models/libraryAgent";
import {
  getLastUsedTeam,
  setLastUsedTeam,
} from "@/components/contextual/TeamPicker/helpers";
import { server } from "@/mocks/mock-server";
import { useOrgTeamStore } from "@/services/org-team/store";
import {
  fireEvent,
  render,
  screen,
  waitFor,
} from "@/tests/integrations/test-utils";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { AgentCardMenu } from "./AgentCardMenu";

const WORKFLOW = {
  id: "library-1",
  graph_id: "graph-1",
  graph_version: 1,
  name: "Morning digest",
  can_access_graph: true,
  organization_id: "org-1",
} as LibraryAgent;

function team(id: string, name: string) {
  return {
    id,
    name,
    slug: id,
    isDefault: name === "General",
    joinPolicy: "OPEN",
    orgId: "org-1",
  };
}

beforeEach(() => {
  vi.stubEnv("NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS", "true");
  window.localStorage.clear();
  openOrganization();
});

afterEach(() => vi.unstubAllEnvs());

function openOrganization({ isPersonal = false, hasTeams = true } = {}) {
  useOrgTeamStore.setState({
    activeOrgID: "org-1",
    orgs: [
      {
        id: "org-1",
        name: "Acme",
        slug: "acme",
        avatarUrl: null,
        isPersonal,
        memberCount: 3,
      },
    ],
    teams: hasTeams
      ? [
          team("team-general", "General"),
          team("team-design", "Design"),
          team("team-finance", "Finance"),
        ]
      : [],
    isLoaded: true,
  });
}

async function openMenu(workflow: LibraryAgent) {
  render(<AgentCardMenu agent={workflow} />);
  fireEvent.pointerDown(screen.getByRole("button", { name: "More actions" }), {
    button: 0,
  });
  return await screen.findByRole("menuitem", { name: "Duplicate workflow" });
}

function noteCopies() {
  const sent: (string | null)[] = [];
  server.use(
    getPostV2ForkLibraryAgentMockHandler(({ request }) => {
      sent.push(request.headers.get("X-Team-Id"));
      return WORKFLOW;
    }),
  );
  return sent;
}

it.each([
  { what: "a team's workflow", owner: "team-finance" },
  { what: "a company-wide workflow", owner: null },
])("asks where a copy of $what goes, from the team picked last", async (at) => {
  setLastUsedTeam("org-1", "team-design");
  const sent = noteCopies();
  fireEvent.click(await openMenu({ ...WORKFLOW, team_id: at.owner }));
  await screen.findByRole("button", { name: "Duplicate to Design" });
  expect(
    screen.getByText("Everyone in Design can run and change the duplicate."),
  ).toBeDefined();
  expect(sent).toEqual([]);

  fireEvent.click(screen.getByRole("button", { name: "Change the team" }));
  fireEvent.click(await screen.findByRole("radio", { name: /^Finance/ }));
  fireEvent.click(
    await screen.findByRole("button", { name: "Duplicate to Finance" }),
  );

  await waitFor(() => expect(sent).toEqual(["team-finance"]));
  await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
  expect(getLastUsedTeam("org-1")).toBe("team-finance");
});

it("starts in General when no team was picked", async () => {
  fireEvent.click(await openMenu({ ...WORKFLOW, team_id: "team-finance" }));

  expect(
    await screen.findByRole("button", { name: "Duplicate to General" }),
  ).toBeDefined();
});

it("copies nothing while the teams can't be loaded, and says so", async () => {
  openOrganization({ hasTeams: false });
  const sent = noteCopies();
  fireEvent.click(await openMenu({ ...WORKFLOW, team_id: "team-finance" }));

  await screen.findByText("Couldn't load your teams.");
  const duplicate = screen.getByRole("button", { name: "Duplicate" });
  expect(duplicate).toHaveProperty("disabled", true);
  fireEvent.click(duplicate);
  expect(sent).toEqual([]);
});

it("names no team for a copy in the person's own organization", async () => {
  openOrganization({ isPersonal: true });
  const sent = noteCopies();

  fireEvent.click(await openMenu({ ...WORKFLOW, team_id: null }));

  await waitFor(() => expect(sent).toEqual([null]));
});
