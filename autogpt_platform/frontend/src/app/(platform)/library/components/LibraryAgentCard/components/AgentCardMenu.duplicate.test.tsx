import { servePlan } from "@/app/(platform)/components/PlanLine/__tests__/serve-plan";
import { getPostV2ForkLibraryAgentMockHandler } from "@/app/api/__generated__/endpoints/library/library.msw";
import type { LibraryAgent } from "@/app/api/__generated__/models/libraryAgent";
import {
  getLastUsedTeam,
  setLastUsedTeam,
} from "@/components/contextual/TeamPicker/helpers";
import { Toaster } from "@/components/molecules/Toast/toaster";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import type { User } from "@/lib/auth/types";
import { server } from "@/mocks/mock-server";
import { useOrgTeamStore } from "@/services/org-team/store";
import {
  act,
  fireEvent,
  render,
  screen,
  waitFor,
} from "@/tests/integrations/test-utils";
import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import userEvent from "@testing-library/user-event";
import { ShareServer } from "../../ShareAgentDialog/__tests__/share-place";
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
  servePlan("active");
});

afterEach(() => {
  vi.unstubAllEnvs();
  useAuthStore.setState({ user: null });
});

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

async function openMenu(workflow: LibraryAgent, pageTeamId?: string) {
  render(
    <>
      <AgentCardMenu agent={workflow} pageTeamId={pageTeamId} />
      <Toaster />
    </>,
  );
  fireEvent.pointerDown(screen.getByRole("button", { name: "More actions" }), {
    button: 0,
  });
  return await screen.findByRole("menuitem", { name: "Duplicate workflow" });
}

function noteCopies() {
  const sent: (string | null)[] = [];
  server.use(
    getPostV2ForkLibraryAgentMockHandler(({ request }) => {
      const teamId = request.headers.get("X-Team-Id");
      sent.push(teamId);
      return {
        ...WORKFLOW,
        owner_type: teamId ? "TEAM" : "ORG",
        team_id: teamId,
      };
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
  expect(await screen.findByText("Duplicated to Finance")).toBeDefined();
  await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
  expect(getLastUsedTeam("org-1")).toBe("team-finance");
});

it("starts in General when no team was picked", async () => {
  fireEvent.click(await openMenu({ ...WORKFLOW, team_id: "team-finance" }));

  expect(
    await screen.findByRole("button", { name: "Duplicate to General" }),
  ).toBeDefined();
});

it("says who gets the copy in a team of one", async () => {
  useOrgTeamStore.setState((state) => ({
    teams: state.teams.map((each) => ({ ...each, memberCount: 1 })),
  }));
  fireEvent.click(await openMenu({ ...WORKFLOW, team_id: "team-finance" }));

  expect(
    await screen.findByText(
      "You're the only one in General so far. Everyone who joins can run and change the duplicate.",
    ),
  ).toBeDefined();
});

it("starts on the team whose page it is on, and remembers it once it is used", async () => {
  setLastUsedTeam("org-1", "team-design");
  noteCopies();
  fireEvent.click(
    await openMenu({ ...WORKFLOW, team_id: "team-finance" }, "team-finance"),
  );

  expect(
    await screen.findByRole("button", { name: "Duplicate to Finance" }),
  ).toBeDefined();
  expect(getLastUsedTeam("org-1")).toBe("team-design");

  fireEvent.click(screen.getByRole("button", { name: "Duplicate to Finance" }));
  await screen.findByText("Duplicated to Finance");
  expect(getLastUsedTeam("org-1")).toBe("team-finance");
});

it("copies a workflow of another organization beside it, without asking", async () => {
  const sent: (string | null)[][] = [];
  server.use(
    getPostV2ForkLibraryAgentMockHandler(({ request }) => {
      sent.push([
        request.headers.get("X-Org-Id"),
        request.headers.get("X-Team-Id"),
      ]);
      return { ...WORKFLOW, organization_id: "org-2", team_id: "team-ops" };
    }),
  );
  fireEvent.click(
    await openMenu({
      ...WORKFLOW,
      organization_id: "org-2",
      team_id: "team-ops",
    }),
  );

  expect(await screen.findByText("Workflow duplicated")).toBeDefined();
  expect(sent).toEqual([["org-2", "team-ops"]]);
  expect(screen.queryByRole("dialog")).toBeNull();
});

it("says that a company-wide copy is for the whole company", async () => {
  useAuthStore.setState({ user: { id: "me" } as User });
  server.use(
    http.get("*/api/orgs/org-1/members", () =>
      HttpResponse.json([
        { id: "m-1", user_id: "me", is_owner: true, is_admin: false },
      ]),
    ),
  );
  const sent = noteCopies();
  fireEvent.click(await openMenu({ ...WORKFLOW, team_id: "team-finance" }));
  fireEvent.click(
    await screen.findByRole("button", { name: "Change the team" }),
  );
  fireEvent.click(await screen.findByRole("radio", { name: /^Acme/ }));
  fireEvent.click(
    await screen.findByRole("button", { name: "Duplicate to Acme" }),
  );

  expect(await screen.findByText("Duplicated for all of Acme")).toBeDefined();
  expect(sent).toEqual([null]);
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

  fireEvent.click(screen.getByRole("button", { name: "Try again" }));
  expect(useOrgTeamStore.getState().teamRetries).toBe(1);
  act(() =>
    useOrgTeamStore.setState({ teams: [team("team-general", "General")] }),
  );
  expect(
    screen.getByRole("button", { name: "Duplicate to General" }),
  ).toHaveProperty("disabled", false);
});

it("names no team for a copy in the person's own organization", async () => {
  openOrganization({ isPersonal: true });
  const sent = noteCopies();

  fireEvent.click(await openMenu({ ...WORKFLOW, team_id: null }));

  await waitFor(() => expect(sent).toEqual([null]));
});

it("duplicates from the share box on a team's page as the menu does: from that team, and gives focus back to the dots", async () => {
  const user = userEvent.setup();
  setLastUsedTeam("org-1", "team-design");
  const place = new ShareServer();
  place.listing = { failsWith: 404 };
  place.versions = { failsWith: 404 };
  place.listen();
  render(
    <AgentCardMenu
      agent={{
        ...WORKFLOW,
        can_access_graph: false,
        store_listing_version_id: "listing-version-1",
      }}
      pageTeamId="team-finance"
    />,
  );
  const dots = screen.getByRole("button", { name: "More actions" });

  async function openForm() {
    await user.click(dots);
    await user.click(
      await screen.findByRole("menuitem", { name: "Share with a team" }),
    );
    await user.click(
      await screen.findByRole("button", { name: "Duplicate workflow" }),
    );
    const form = await screen.findByRole("dialog", {
      name: "Duplicate workflow",
    });
    // Its button has gone, and focus stays in the dialog.
    await waitFor(() =>
      expect(form.contains(document.activeElement)).toBe(true),
    );
  }

  await openForm();
  await user.keyboard("{Escape}");
  await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
  await waitFor(() => expect(document.activeElement).toBe(dots));

  // Opened again, it begins with the box, and a copy that was made closes it.
  const sent = noteCopies();
  await openForm();
  await user.click(
    await screen.findByRole("button", { name: "Duplicate to Finance" }),
  );
  await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
  await waitFor(() => expect(document.activeElement).toBe(dots));
  expect(sent).toEqual(["team-finance"]);
  expect(getLastUsedTeam("org-1")).toBe("team-finance");
});
