import { getGetV2ListWorkspacesMockHandler } from "@/app/api/__generated__/endpoints/orgs/orgs.msw";
import { getGetV2ListWorkspacesQueryKey } from "@/app/api/__generated__/endpoints/orgs/orgs";
import { getGetV2ListGrantsOnAGraphQueryKey } from "@/app/api/__generated__/endpoints/grants/grants";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import type { LibraryAgent } from "@/app/api/__generated__/models/libraryAgent";
import { server } from "@/mocks/mock-server";
import { useOrgTeamStore } from "@/services/org-team/store";
import {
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

const TEAM_ADMINS_MAY_SHARE =
  "Only an admin of the team this workflow belongs to, or an organization owner or admin, can share it.";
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
      http.get(GRANTS_URL, () => HttpResponse.json([GRANT], { status: 200 })),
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
      http.get(GRANTS_URL, () => HttpResponse.json([], { status: 200 })),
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
      http.get(GRANTS_URL, () => HttpResponse.json([], { status: 200 })),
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
      http.get(GRANTS_URL, () => HttpResponse.json([], { status: 200 })),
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
        http.get(GRANTS_URL, () => HttpResponse.json([], { status: 200 })),
      );

      renderDialog({ ...AGENT, owner_type: ownerType });

      await screen.findByTestId("share-agent-dialog");
      expect(
        screen.queryByTestId("share-restriction")?.textContent ?? null,
      ).toBe(restriction);
    },
  );

  it("explains whose connections a run uses only when the team may run it", async () => {
    server.use(
      http.get(GRANTS_URL, () => HttpResponse.json([], { status: 200 })),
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
      http.get(GRANTS_URL, () => HttpResponse.json([GRANT], { status: 200 })),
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
