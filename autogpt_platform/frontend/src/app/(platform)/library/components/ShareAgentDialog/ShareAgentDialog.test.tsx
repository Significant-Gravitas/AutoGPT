import {
  getGetV2ListWorkspacesMockHandler,
  getPostV2SelfJoinOpenWorkspaceMockHandler,
} from "@/app/api/__generated__/endpoints/orgs/orgs.msw";
import { getGetV2ListWorkspacesQueryKey } from "@/app/api/__generated__/endpoints/orgs/orgs";
import { getGetV2ListGrantsOnAGraphQueryKey } from "@/app/api/__generated__/endpoints/grants/grants";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import type { LibraryAgent } from "@/app/api/__generated__/models/libraryAgent";
import { server } from "@/mocks/mock-server";
import { useOrgTeamStore } from "@/services/org-team/store";
import {
  act,
  fireEvent,
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import type { ReactNode } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { Toaster } from "@/components/molecules/Toast/toaster";
import { JoinTeamToShare } from "./components/JoinTeamToShare/JoinTeamToShare";
import { ShareAgentDialog } from "./ShareAgentDialog";

// happy-dom can't render Radix Dialog portals — mock the molecule so an open
// dialog's body renders inline regardless of media-query state. A closed one,
// such as the plan activation dialog the test providers mount, shows nothing.
function MockDialog({
  children,
  controlled,
}: {
  children: ReactNode;
  controlled?: { isOpen: boolean };
}) {
  if (controlled && !controlled.isOpen) return null;
  return <div role="dialog">{children}</div>;
}
function MockDialogContent({ children }: { children: ReactNode }) {
  return <>{children}</>;
}
function MockDialogFooter({ children }: { children: ReactNode }) {
  return <>{children}</>;
}
MockDialog.Content = MockDialogContent;
MockDialog.Footer = MockDialogFooter;
vi.mock("@/components/molecules/Dialog/Dialog", () => ({ Dialog: MockDialog }));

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

const WORKSPACES = [TEAM_A, TEAM_B].map((team) => ({
  id: team.id,
  name: team.name,
  slug: team.slug,
  description: null,
  is_default: team.isDefault,
  join_policy: team.joinPolicy,
  org_id: team.orgId,
  member_count: 1,
  is_member: true,
  created_at: new Date("2026-07-01T00:00:00Z"),
}));

const AGENT = {
  graph_id: "graph-1",
  graph_version: 3,
  name: "My Agent",
  can_access_graph: true,
} as unknown as LibraryAgent;

const GRANTS_URL =
  "http://localhost:3000/api/proxy/api/orgs/org-1/graphs/graph-1/grants";
const WORKSPACES_URL =
  "http://localhost:3000/api/proxy/api/orgs/org-1/workspaces";

const TEAM_ADMINS_MAY_SHARE =
  "Only an admin of the team this workflow belongs to, or an organization owner or admin in that team, can share it.";
const ORG_ADMINS_MAY_SHARE =
  "Only an organization owner or admin can share a workflow that belongs to the organization.";
const ITS_OWNER_MAY_SHARE =
  "Only this workflow's owner, or an organization owner or admin, can share it.";

const GRANT = {
  id: "grant-1",
  agent_graph_id: "graph-1",
  agent_graph_version: 3,
  follow_latest: false,
  principal_type: "TEAM",
  principal_id: "team-a",
  capability: "EXECUTE",
  credential_mode: "CONSUMER",
  org_id: "org-1",
  created_by_user_id: "u1",
  created_at: new Date("2026-07-01T00:00:00Z").toISOString(),
};

// What the server says with a workflow's shares: whether the person may share
// it, and the team to join first when joining it would let them.
const GROWTH_TO_JOIN = { id: TEAM_A.id, name: TEAM_A.name, can_join: true };

function listing(
  grants: (typeof GRANT)[],
  standing: {
    may_share?: boolean;
    cannot_share_reason?: string | null;
    team_to_join?: typeof GROWTH_TO_JOIN | null;
  } = {},
) {
  return {
    grants,
    may_share: true,
    cannot_share_reason: null,
    team_to_join: null,
    ...standing,
  };
}

// A workflow of Growth's, opened from a library entry in Platform, a team
// the person is in.
const GROWTHS_AGENT_IN_PLATFORM = {
  ...AGENT,
  owner_type: "TEAM",
  team_id: TEAM_B.id,
} as unknown as LibraryAgent;
const SHARED_WITH_PLATFORM = { ...GRANT, principal_id: "team-b" };

function workspacesOutsideGrowth(joinPolicy: "OPEN" | "PRIVATE") {
  return WORKSPACES.map((team) =>
    team.id === TEAM_A.id
      ? { ...team, join_policy: joinPolicy, is_member: false }
      : team,
  );
}

function seedTeams(teams: (typeof TEAM_A)[] = [TEAM_A, TEAM_B]) {
  useOrgTeamStore.setState({
    activeOrgID: "org-1",
    activeTeamID: null,
    orgs: [],
    teams,
    isLoaded: true,
  });
}

function renderDialog(agent: LibraryAgent = AGENT) {
  return render(<ShareAgentDialog agent={agent} isOpen setIsOpen={() => {}} />);
}

async function openTeamSelect() {
  const select = await screen.findByRole("combobox", { name: "Team" });
  await waitFor(() => expect(select.hasAttribute("disabled")).toBe(false));
  fireEvent.click(select);
}

// For a test that reads what the dialog asked the server.
function testQueryClient() {
  return new QueryClient({ defaultOptions: { queries: { retry: false } } });
}

// Longer than any request a failure would set off a moment late.
const QUIET_MS = 200;

// A failure the dialog must not answer by asking the server again: give it
// time to send any such request, even late, and let every request finish,
// before the test counts them.
async function settle(queryClient: QueryClient) {
  await act(() => new Promise((resolve) => setTimeout(resolve, QUIET_MS)));
  await waitFor(() => expect(queryClient.isFetching()).toBe(0));
}

function renderWithToasts(agent: LibraryAgent, queryClient: QueryClient) {
  return render(
    <>
      <ShareAgentDialog agent={agent} isOpen setIsOpen={() => {}} />
      <Toaster />
    </>,
    { queryClient },
  );
}

beforeEach(() => {
  vi.stubEnv("NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS", "true");
  seedTeams();
  server.use(getGetV2ListWorkspacesMockHandler(WORKSPACES));
});

afterEach(() => vi.unstubAllEnvs());

describe("ShareAgentDialog", () => {
  it("hides a directly opened dialog and never fetches team or grant data when disabled", () => {
    vi.stubEnv("NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS", "false");
    const queryClient = new QueryClient();
    const setIsOpen = vi.fn();

    render(
      <QueryClientProvider client={queryClient}>
        <ShareAgentDialog agent={AGENT} isOpen setIsOpen={setIsOpen} />
      </QueryClientProvider>,
    );

    expect(screen.queryByRole("dialog")).toBeNull();
    expect(setIsOpen).toHaveBeenCalledWith(false);
    for (const key of [
      getGetV2ListWorkspacesQueryKey("org-1"),
      getGetV2ListGrantsOnAGraphQueryKey("org-1", "graph-1"),
    ]) {
      expect(queryClient.getQueryState(key)?.fetchStatus).toBe("idle");
    }
  });

  it("closes an already open populated dialog when the flag turns off", async () => {
    server.use(
      http.get(GRANTS_URL, () =>
        HttpResponse.json(listing([GRANT]), { status: 200 }),
      ),
    );
    const setIsOpen = vi.fn();
    const view = render(
      <ShareAgentDialog agent={AGENT} isOpen setIsOpen={setIsOpen} />,
    );
    await screen.findByTestId("share-grant-row");

    vi.stubEnv("NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS", "false");
    view.rerender(
      <ShareAgentDialog agent={AGENT} isOpen setIsOpen={setIsOpen} />,
    );

    expect(screen.queryByRole("dialog")).toBeNull();
    expect(screen.queryByText("Growth")).toBeNull();
    expect(setIsOpen).toHaveBeenCalledWith(false);
  });

  it("creates a grant pinned to the current version with the chosen team and capability", async () => {
    let body: Record<string, unknown> | null = null;
    server.use(
      http.get(GRANTS_URL, () =>
        HttpResponse.json(listing([]), { status: 200 }),
      ),
      http.post(GRANTS_URL, async (info) => {
        body = (await info.request.json()) as Record<string, unknown>;
        return HttpResponse.json(GRANT, { status: 200 });
      }),
    );

    renderDialog();

    await openTeamSelect();
    fireEvent.click(await screen.findByRole("option", { name: "Growth" }));

    await userEvent.click(screen.getByRole("button", { name: "Share" }));

    await waitFor(() => expect(body).not.toBeNull());
    expect(body).toMatchObject({
      principal_type: "TEAM",
      principal_id: "team-a",
      capability: "EXECUTE",
      follow_latest: false,
      graph_version: 3,
    });
  });

  it("shares the latest version with view access when toggled", async () => {
    let body: Record<string, unknown> | null = null;
    server.use(
      http.get(GRANTS_URL, () =>
        HttpResponse.json(listing([]), { status: 200 }),
      ),
      http.post(GRANTS_URL, async (info) => {
        body = (await info.request.json()) as Record<string, unknown>;
        return HttpResponse.json(GRANT, { status: 200 });
      }),
    );

    renderDialog();

    await openTeamSelect();
    fireEvent.click(await screen.findByRole("option", { name: "Platform" }));

    fireEvent.click(screen.getByRole("combobox", { name: "Access" }));
    fireEvent.click(await screen.findByRole("option", { name: "Can view" }));

    fireEvent.click(
      screen.getByRole("switch", { name: "Always share latest version" }),
    );

    await userEvent.click(screen.getByRole("button", { name: "Share" }));

    await waitFor(() => expect(body).not.toBeNull());
    expect(body).toMatchObject({
      principal_id: "team-b",
      capability: "VIEW",
      follow_latest: true,
      graph_version: null,
    });
  });

  it("never offers to run the workflow on the sharer's connections", async () => {
    let body: Record<string, unknown> | null = null;
    server.use(
      http.get(GRANTS_URL, () =>
        HttpResponse.json(listing([]), { status: 200 }),
      ),
      http.post(GRANTS_URL, async (info) => {
        body = (await info.request.json()) as Record<string, unknown>;
        return HttpResponse.json(GRANT, { status: 200 });
      }),
    );

    renderDialog();

    expect(
      await screen.findByText(
        "They run it with their own connections, or ones their team or organization lets them use.",
      ),
    ).toBeDefined();
    expect(screen.queryByRole("combobox", { name: "Credentials" })).toBeNull();

    await openTeamSelect();
    fireEvent.click(await screen.findByRole("option", { name: "Growth" }));
    await userEvent.click(screen.getByRole("button", { name: "Share" }));

    await waitFor(() => expect(body).not.toBeNull());
    expect(Object.prototype.hasOwnProperty.call(body, "credential_mode")).toBe(
      false,
    );
  });

  it.each([
    ["a team", "TEAM", TEAM_ADMINS_MAY_SHARE],
    ["the organization", "ORG", ORG_ADMINS_MAY_SHARE],
    ["a person", "USER", null],
  ] as const)(
    "says who can share a workflow that belongs to %s before anyone tries",
    async (_owner, ownerType, restriction) => {
      server.use(
        http.get(GRANTS_URL, () =>
          HttpResponse.json(listing([]), { status: 200 }),
        ),
      );

      renderDialog({ ...AGENT, owner_type: ownerType });

      await screen.findByRole("combobox", { name: "Team" });
      expect(
        screen.queryByTestId("share-restriction")?.textContent ?? null,
      ).toBe(restriction);
    },
  );

  it("explains whose connections a run uses only when the team may run it", async () => {
    server.use(
      http.get(GRANTS_URL, () =>
        HttpResponse.json(listing([]), { status: 200 }),
      ),
    );
    const note =
      "They run it with their own connections, or ones their team or organization lets them use.";

    renderDialog();
    expect(await screen.findByText(note)).toBeDefined();

    fireEvent.click(screen.getByRole("combobox", { name: "Access" }));
    fireEvent.click(await screen.findByRole("option", { name: "Can view" }));

    await waitFor(() => expect(screen.queryByText(note)).toBeNull());
  });

  it.each([
    ["a team", "TEAM", TEAM_ADMINS_MAY_SHARE],
    ["the organization", "ORG", ORG_ADMINS_MAY_SHARE],
    ["a person", "USER", ITS_OWNER_MAY_SHARE],
  ] as const)(
    "says who can share a workflow that belongs to %s, and offers no sharing or revoking, to someone the server won't let share",
    async (_owner, ownerType, expected) => {
      server.use(
        http.get(GRANTS_URL, () =>
          HttpResponse.json(
            {
              detail:
                "Only an organization owner or admin can see who it's shared with",
            },
            { status: 403 },
          ),
        ),
      );

      renderDialog({ ...AGENT, owner_type: ownerType });

      expect((await screen.findByTestId("share-not-allowed")).textContent).toBe(
        expected,
      );
      expect(screen.queryByRole("button", { name: "Share" })).toBeNull();
      expect(screen.queryByRole("button", { name: "Revoke" })).toBeNull();
      expect(screen.queryByRole("combobox", { name: "Team" })).toBeNull();
      expect(screen.queryByText(/Couldn.t load existing shares/)).toBeNull();
    },
  );

  it("lists existing grants and revokes one", async () => {
    let deleted = false;
    server.use(
      http.get(GRANTS_URL, () =>
        HttpResponse.json(listing([GRANT]), { status: 200 }),
      ),
      http.delete(`${GRANTS_URL}/grant-1`, () => {
        deleted = true;
        return new HttpResponse(null, { status: 204 });
      }),
    );

    renderDialog();

    // The row names the team it was shared with, and what it may do.
    const row = await screen.findByTestId("share-grant-row");
    expect(await within(row).findByText("Growth")).toBeDefined();
    expect(within(row).getByText(/Can run · v3/)).toBeDefined();

    await userEvent.click(screen.getByRole("button", { name: "Revoke" }));
    await waitFor(() => expect(deleted).toBe(true));
  });
});

describe("ShareAgentDialog, as the server says whether they may share", () => {
  it("asks them to join the workflow's own team, even from an entry in a team they're in, and still lists and revokes its shares", async () => {
    let deleted = false;
    server.use(
      http.get(GRANTS_URL, () =>
        HttpResponse.json(
          listing([SHARED_WITH_PLATFORM], {
            may_share: false,
            team_to_join: GROWTH_TO_JOIN,
          }),
          { status: 200 },
        ),
      ),
      http.delete(`${GRANTS_URL}/grant-1`, () => {
        deleted = true;
        return new HttpResponse(null, { status: 204 });
      }),
    );

    renderDialog(GROWTHS_AGENT_IN_PLATFORM);

    const joinFirst = await screen.findByTestId("share-join-first");
    expect(
      within(joinFirst).getByText("Join Growth to share its workflows."),
    ).toBeDefined();
    expect(
      within(joinFirst).getByText(
        "You can still see which teams this workflow is shared with, and revoke their access.",
      ),
    ).toBeDefined();
    expect(screen.queryByRole("button", { name: "Share" })).toBeNull();
    expect(screen.queryByRole("combobox", { name: "Team" })).toBeNull();
    expect(screen.queryByTestId("share-restriction")).toBeNull();

    const row = screen.getByTestId("share-grant-row");
    expect(await within(row).findByText("Platform")).toBeDefined();
    await userEvent.click(within(row).getByRole("button", { name: "Revoke" }));
    await waitFor(() => expect(deleted).toBe(true));
  });

  it("joins an open team from the dialog, and then offers to share", async () => {
    let joined = false;
    seedTeams([TEAM_B]);
    server.use(
      getGetV2ListWorkspacesMockHandler(() =>
        joined ? WORKSPACES : workspacesOutsideGrowth("OPEN"),
      ),
      getPostV2SelfJoinOpenWorkspaceMockHandler((info) => {
        joined = info.params.wsId === TEAM_A.id;
        return { ...WORKSPACES[0], is_member: true };
      }),
      http.get(GRANTS_URL, () =>
        HttpResponse.json(
          joined
            ? listing([])
            : listing([], { may_share: false, team_to_join: GROWTH_TO_JOIN }),
          { status: 200 },
        ),
      ),
    );

    renderDialog(GROWTHS_AGENT_IN_PLATFORM);

    await userEvent.click(
      await screen.findByRole("button", { name: "Join Growth" }),
    );

    expect(await screen.findByRole("combobox", { name: "Team" })).toBeDefined();
    expect(joined).toBe(true);
    expect(screen.queryByTestId("share-join-first")).toBeNull();
    await waitFor(() =>
      expect(useOrgTeamStore.getState().teams.map((team) => team.id)).toEqual([
        TEAM_A.id,
        TEAM_B.id,
      ]),
    );
  });

  it("says one of a private team's admins needs to add them, and offers no join", async () => {
    server.use(
      http.get(GRANTS_URL, () =>
        HttpResponse.json(
          listing([], {
            may_share: false,
            team_to_join: { ...GROWTH_TO_JOIN, can_join: false },
          }),
          { status: 200 },
        ),
      ),
    );

    renderDialog(GROWTHS_AGENT_IN_PLATFORM);

    const joinFirst = await screen.findByTestId("share-join-first");
    expect(
      within(joinFirst).getByText(
        "Growth is private, so one of its admins needs to add you. You can still see which teams this workflow is shared with, and revoke their access.",
      ),
    ).toBeDefined();
    expect(within(joinFirst).queryByRole("button")).toBeNull();
  });

  it("offers the share form when the server says they may share, whichever team the entry is in", async () => {
    server.use(
      getGetV2ListWorkspacesMockHandler(workspacesOutsideGrowth("OPEN")),
      http.get(GRANTS_URL, () =>
        HttpResponse.json(listing([SHARED_WITH_PLATFORM]), { status: 200 }),
      ),
    );

    renderDialog({
      ...AGENT,
      owner_type: "TEAM",
      team_id: TEAM_A.id,
    } as unknown as LibraryAgent);

    // The row names its team once both the shares and the teams have loaded.
    await waitFor(() =>
      expect(screen.getByTestId("share-grant-row").textContent).toContain(
        "Platform",
      ),
    );
    expect(screen.getByRole("combobox", { name: "Team" })).toBeDefined();
    expect(screen.getByRole("button", { name: "Share" })).toBeDefined();
    expect(screen.queryByTestId("share-join-first")).toBeNull();
  });

  it("says they can't share when the server names no team to join, and still lists and revokes its shares", async () => {
    let deleted = false;
    server.use(
      http.get(GRANTS_URL, () =>
        HttpResponse.json(
          listing([SHARED_WITH_PLATFORM], { may_share: false }),
          { status: 200 },
        ),
      ),
      http.delete(`${GRANTS_URL}/grant-1`, () => {
        deleted = true;
        return new HttpResponse(null, { status: 204 });
      }),
    );

    renderDialog(GROWTHS_AGENT_IN_PLATFORM);

    expect((await screen.findByTestId("share-cannot-share")).textContent).toBe(
      "You can’t share this workflow.",
    );
    expect(screen.queryByRole("button", { name: "Share" })).toBeNull();
    expect(screen.queryByTestId("share-join-first")).toBeNull();
    await userEvent.click(
      within(screen.getByTestId("share-grant-row")).getByRole("button", {
        name: "Revoke",
      }),
    );
    await waitFor(() => expect(deleted).toBe(true));
  });

  it("shows a placeholder, not the form, until the server says whether they may share", async () => {
    let answer!: () => void;
    const answered = new Promise<void>((resolve) => {
      answer = resolve;
    });
    server.use(
      http.get(GRANTS_URL, async () => {
        await answered;
        return HttpResponse.json(listing([]), { status: 200 });
      }),
    );

    renderDialog(GROWTHS_AGENT_IN_PLATFORM);

    try {
      expect(await screen.findByTestId("share-form-loading")).toBeDefined();
      expect(screen.queryByRole("combobox", { name: "Team" })).toBeNull();
      expect(screen.queryByRole("button", { name: "Share" })).toBeNull();
    } finally {
      answer();
    }

    expect(await screen.findByRole("combobox", { name: "Team" })).toBeDefined();
    expect(screen.queryByTestId("share-form-loading")).toBeNull();
  });

  it("shows the error, not the form, when the shares can't be loaded", async () => {
    server.use(
      http.get(GRANTS_URL, () =>
        HttpResponse.json({ detail: "Database unavailable" }, { status: 500 }),
      ),
    );

    renderDialog(GROWTHS_AGENT_IN_PLATFORM);

    expect(
      await screen.findByText(/Couldn.t load existing shares/),
    ).toBeDefined();
    expect(screen.queryByRole("combobox", { name: "Team" })).toBeNull();
    expect(screen.queryByRole("button", { name: "Share" })).toBeNull();
    expect(screen.queryByTestId("share-form-loading")).toBeNull();
  });

  it("asks the server again after a refused share, and shows the team it now says to join", async () => {
    let refused = false;
    server.use(
      http.get(GRANTS_URL, () =>
        HttpResponse.json(
          refused
            ? listing([], { may_share: false, team_to_join: GROWTH_TO_JOIN })
            : listing([]),
          { status: 200 },
        ),
      ),
      http.post(GRANTS_URL, () => {
        refused = true;
        return HttpResponse.json(
          { detail: "Join this workflow's team to share it." },
          { status: 403 },
        );
      }),
    );

    renderDialog(GROWTHS_AGENT_IN_PLATFORM);

    await openTeamSelect();
    fireEvent.click(await screen.findByRole("option", { name: "Platform" }));
    await userEvent.click(screen.getByRole("button", { name: "Share" }));

    const joinFirst = await screen.findByTestId("share-join-first");
    expect(
      within(joinFirst).getByText("Join Growth to share its workflows."),
    ).toBeDefined();
    expect(screen.queryByRole("button", { name: "Share" })).toBeNull();
  });

  it.each([
    [
      "their role in the team doesn't cover its workflows",
      "team_role",
      [SHARED_WITH_PLATFORM],
      "Your role in this workflow's team doesn't cover its workflows, so you can't share it. One of the team's admins can change your role.",
    ],
    [
      "the team was deleted",
      "team_deleted",
      [SHARED_WITH_PLATFORM],
      "This workflow's team was deleted, so it can't be shared. You can still revoke access for the teams below.",
    ],
    [
      "the team was deleted and nothing is shared",
      "team_deleted",
      [],
      "This workflow's team was deleted, so it can't be shared.",
    ],
    [
      "only others may share it",
      "not_allowed",
      [SHARED_WITH_PLATFORM],
      TEAM_ADMINS_MAY_SHARE,
    ],
  ] as const)(
    "says why they can't share when %s, and what they can do",
    async (_why, reason, grants, copy) => {
      server.use(
        http.get(GRANTS_URL, () =>
          HttpResponse.json(
            listing([...grants], {
              may_share: false,
              cannot_share_reason: reason,
            }),
            { status: 200 },
          ),
        ),
      );

      renderDialog(GROWTHS_AGENT_IN_PLATFORM);

      expect(
        (await screen.findByTestId("share-cannot-share")).textContent,
      ).toBe(copy);
      expect(screen.queryByRole("button", { name: "Share" })).toBeNull();
      expect(screen.queryAllByTestId("share-grant-row")).toHaveLength(
        grants.length,
      );
    },
  );

  it("keeps the join view and says so when joining the team fails", async () => {
    let shareLoads = 0;
    let teamLoads = 0;
    server.use(
      getGetV2ListWorkspacesMockHandler(() => {
        teamLoads += 1;
        return workspacesOutsideGrowth("OPEN");
      }),
      http.get(GRANTS_URL, () => {
        shareLoads += 1;
        return HttpResponse.json(
          listing([], { may_share: false, team_to_join: GROWTH_TO_JOIN }),
          { status: 200 },
        );
      }),
      http.post(`${WORKSPACES_URL}/team-a/join`, () =>
        HttpResponse.json(
          { detail: "Workspace membership is being removed" },
          { status: 400 },
        ),
      ),
    );

    const queryClient = testQueryClient();

    renderWithToasts(GROWTHS_AGENT_IN_PLATFORM, queryClient);

    await userEvent.click(
      await screen.findByRole("button", { name: "Join Growth" }),
    );

    expect(await screen.findByText("Couldn't join team")).toBeDefined();
    await settle(queryClient);
    expect(screen.getByTestId("share-join-first")).toBeDefined();
    expect([shareLoads, teamLoads]).toEqual([1, 1]);
  });

  it("asks the server again when the team it shares with is gone, and drops that team from the choice", async () => {
    let platformDeleted = false;
    let shareLoads = 0;
    let teamLoads = 0;
    server.use(
      getGetV2ListWorkspacesMockHandler(() => {
        teamLoads += 1;
        return platformDeleted
          ? WORKSPACES.filter((team) => team.id !== TEAM_B.id)
          : WORKSPACES;
      }),
      http.get(GRANTS_URL, () => {
        shareLoads += 1;
        return HttpResponse.json(listing([]), { status: 200 });
      }),
      http.post(GRANTS_URL, () => {
        platformDeleted = true;
        return HttpResponse.json(
          { detail: "Team #team-b not found in this organization" },
          { status: 404 },
        );
      }),
    );

    renderWithToasts(AGENT, testQueryClient());

    await openTeamSelect();
    fireEvent.click(await screen.findByRole("option", { name: "Platform" }));
    await userEvent.click(screen.getByRole("button", { name: "Share" }));

    expect(await screen.findByText("Failed to share workflow")).toBeDefined();
    await waitFor(() => expect([shareLoads, teamLoads]).toEqual([2, 2]));
    // Once the reloaded list arrives, the deleted team is no longer chosen,
    // so Share can't send it again.
    await waitFor(() =>
      expect(
        screen.getByRole("button", { name: "Share" }).hasAttribute("disabled"),
      ).toBe(true),
    );
    await openTeamSelect();
    await waitFor(() =>
      expect(screen.queryByRole("option", { name: "Platform" })).toBeNull(),
    );
    expect(screen.getByRole("option", { name: "Growth" })).toBeDefined();
  });

  it("doesn't ask the server again when a share fails for another reason", async () => {
    let shareLoads = 0;
    let teamLoads = 0;
    server.use(
      getGetV2ListWorkspacesMockHandler(() => {
        teamLoads += 1;
        return WORKSPACES;
      }),
      http.get(GRANTS_URL, () => {
        shareLoads += 1;
        return HttpResponse.json(listing([]), { status: 200 });
      }),
      http.post(GRANTS_URL, () =>
        HttpResponse.json({ detail: "Database unavailable" }, { status: 500 }),
      ),
    );
    const queryClient = testQueryClient();

    renderWithToasts(GROWTHS_AGENT_IN_PLATFORM, queryClient);

    await openTeamSelect();
    fireEvent.click(await screen.findByRole("option", { name: "Platform" }));
    await userEvent.click(screen.getByRole("button", { name: "Share" }));

    expect(await screen.findByText("Failed to share workflow")).toBeDefined();
    await settle(queryClient);
    expect([shareLoads, teamLoads]).toEqual([1, 1]);
    expect(screen.getByRole("combobox", { name: "Team" })).toBeDefined();
  });

  it("offers no Join without an organization to join it in", () => {
    render(
      <JoinTeamToShare
        orgId={null}
        team={GROWTH_TO_JOIN}
        onJoined={() => Promise.resolve()}
      />,
    );

    expect(
      screen
        .getByRole("button", { name: "Join Growth" })
        .hasAttribute("disabled"),
    ).toBe(true);
  });
});
