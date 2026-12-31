import { getPostV2ForkLibraryAgentMockHandler } from "@/app/api/__generated__/endpoints/library/library.msw";
import type { LibraryAgent } from "@/app/api/__generated__/models/libraryAgent";
import { setLastUsedTeam } from "@/components/contextual/TeamPicker/helpers";
import { server } from "@/mocks/mock-server";
import { useOrgTeamStore } from "@/services/org-team/store";
import {
  act,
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

it.each([
  {
    what: "a team's workflow",
    owner: "team-finance",
    picked: "team-design",
    goesTo: "team-finance",
  },
  {
    what: "a company-wide workflow, with a team picked,",
    owner: null,
    picked: "team-design",
    goesTo: "team-design",
  },
  {
    what: "a company-wide workflow, with none picked,",
    owner: null,
    picked: null,
    goesTo: "team-general",
  },
])("a copy of $what goes to $goesTo", async ({ owner, picked, goesTo }) => {
  if (picked) setLastUsedTeam("org-1", picked);
  const sent: (string | null)[] = [];
  server.use(
    getPostV2ForkLibraryAgentMockHandler(({ request }) => {
      sent.push(request.headers.get("X-Team-Id"));
      return WORKFLOW;
    }),
  );

  fireEvent.click(await openMenu({ ...WORKFLOW, team_id: owner }));

  await waitFor(() => expect(sent).toEqual([goesTo]));
});

it("copies no company-wide workflow while the teams can't be loaded", async () => {
  openOrganization({ hasTeams: false });
  const item = await openMenu({ ...WORKFLOW, team_id: null });

  expect(item.getAttribute("aria-disabled")).toBe("true");
  expect(screen.getByText("We couldn't load your teams.")).toBeDefined();

  fireEvent.click(screen.getByRole("menuitem", { name: /Try again$/ }));
  expect(useOrgTeamStore.getState().teamRetries).toBe(1);
  // It stays open, for what comes of it.
  expect(screen.getByRole("menuitem", { name: "Duplicate workflow" })).toBe(
    item,
  );
  act(() =>
    useOrgTeamStore.setState({ teams: [team("team-general", "General")] }),
  );
  expect(item.getAttribute("aria-disabled")).toBeNull();
  expect(screen.queryByText("We couldn't load your teams.")).toBeNull();
});

it("names no team for a copy in the person's own organization", async () => {
  openOrganization({ isPersonal: true });
  const sent: (string | null)[] = [];
  server.use(
    getPostV2ForkLibraryAgentMockHandler(({ request }) => {
      sent.push(request.headers.get("X-Team-Id"));
      return WORKFLOW;
    }),
  );

  fireEvent.click(await openMenu({ ...WORKFLOW, team_id: null }));

  await waitFor(() => expect(sent).toEqual([null]));
});
