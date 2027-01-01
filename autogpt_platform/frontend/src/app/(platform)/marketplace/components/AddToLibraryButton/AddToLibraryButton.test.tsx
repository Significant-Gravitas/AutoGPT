import { servePlan } from "@/app/(platform)/components/PlanLine/__tests__/serve-plan";
import { getGetV2ListLibraryAgentsQueryKey } from "@/app/api/__generated__/endpoints/library/library";
import {
  getGetV2ListLibraryAgentsMockHandler,
  getGetV2ListLibraryAgentsResponseMock,
  getPostV2AddMarketplaceAgentMockHandler,
} from "@/app/api/__generated__/endpoints/library/library.msw";
import {
  getGetV2GetSpecificAgentMockHandler,
  getGetV2GetSpecificAgentResponseMock,
} from "@/app/api/__generated__/endpoints/store/store.msw";
import { LibraryAgent } from "@/app/api/__generated__/models/libraryAgent";
import {
  getLastUsedTeam,
  setLastUsedTeam,
} from "@/components/contextual/TeamPicker/helpers";
import { server } from "@/mocks/mock-server";
import { ORG_HEADER_NAME, TEAM_HEADER_NAME } from "@/services/org-team/headers";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import type { User } from "@/lib/auth/types";
import { useOrgTeamStore } from "@/services/org-team/store";
import {
  act,
  fireEvent,
  render,
  screen,
  waitFor,
} from "@/tests/integrations/test-utils";
import { QueryClient } from "@tanstack/react-query";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { AddToLibraryButton } from "./AddToLibraryButton";

const toastMocks = vi.hoisted(() => ({
  dismiss: vi.fn(),
  toast: vi.fn(),
}));

vi.mock("@/components/molecules/Toast/use-toast", () => ({
  useToast: () => ({
    toast: toastMocks.toast.mockImplementation(() => ({
      dismiss: toastMocks.dismiss,
    })),
  }),
}));

vi.mock("@/lib/auth/hooks/useAuth", () => ({
  useAuth: () => ({ isLoggedIn: true, isUserLoading: false }),
}));

vi.mock("@/services/analytics", () => ({
  analytics: { sendDatafastEvent: vi.fn() },
}));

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
  name: "Design",
  slug: "design",
  isDefault: false,
  joinPolicy: "closed",
  orgId: "org-1",
};

const LIB_AGENT = {
  id: "lib-1",
  name: "Test Agent",
  graph_id: "graph-1",
  organization_id: "org-1",
  team_id: null,
} as unknown as LibraryAgent;

function seedTeams(
  teams: (typeof TEAM_A)[],
  activeTeamID: string | null = null,
  { isPersonal = false } = {},
) {
  useOrgTeamStore.setState({
    activeOrgID: "org-1",
    activeTeamID,
    orgs: [
      {
        id: "org-1",
        name: isPersonal ? "Personal" : "Acme",
        slug: "org-1",
        avatarUrl: null,
        isPersonal,
        memberCount: isPersonal ? 1 : 3,
      },
    ],
    teams,
    isLoaded: true,
  });
}

function renderButton() {
  return render(
    <AddToLibraryButton
      creatorSlug="creator"
      agentSlug="agent"
      agentName="Test Agent"
      agentGraphID="graph-1"
    />,
    { queryClient },
  );
}

async function pickTeam(teamName: string) {
  const menu = screen.getByRole("button", {
    name: "Change the team",
  });
  await waitFor(() => expect(menu).toHaveProperty("disabled", false));
  fireEvent.click(menu);
  fireEvent.click(
    await screen.findByRole("radio", { name: new RegExp(`^${teamName}`) }),
  );
}

function captureAddHeader() {
  const state = { called: 0, teamHeader: "unset" as string | null };
  server.use(
    getPostV2AddMarketplaceAgentMockHandler((info) => {
      state.called += 1;
      state.teamHeader = info.request.headers.get(TEAM_HEADER_NAME);
      return LIB_AGENT;
    }),
  );
  return state;
}

let queryClient: QueryClient;

beforeEach(() => {
  servePlan("active");
  queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  vi.stubEnv("NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS", "true");
  toastMocks.toast.mockClear();
  toastMocks.dismiss.mockClear();
  window.localStorage.clear();
  useOrgTeamStore.setState({
    activeOrgID: null,
    activeTeamID: null,
    orgs: [],
    teams: [],
    isLoaded: false,
  });
  server.use(
    getGetV2ListLibraryAgentsMockHandler(
      getGetV2ListLibraryAgentsResponseMock({ agents: [] }),
    ),
    getGetV2GetSpecificAgentMockHandler(
      getGetV2GetSpecificAgentResponseMock({
        store_listing_version_id: "store-version-1",
      }),
    ),
  );
});

afterEach(() => {
  queryClient.clear();
  useAuthStore.setState({ user: null });
  vi.unstubAllEnvs();
});

describe("AddToLibraryButton", () => {
  it("keeps personal Add working without team choices or remembered team selection when disabled", async () => {
    vi.stubEnv("NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS", "false");
    const personalTeam = { ...TEAM_A, id: "personal-default", isDefault: true };
    seedTeams([personalTeam, TEAM_A, TEAM_B], TEAM_B.id);
    setLastUsedTeam("org-1", TEAM_B.id);
    const add = captureAddHeader();
    renderButton();

    const button = screen.getByRole("button", {
      name: "Add Test Agent to library",
    });
    await waitFor(() => expect(button).toHaveProperty("disabled", false));
    expect(
      screen.queryByRole("button", { name: "Change the team" }),
    ).toBeNull();
    expect(screen.queryByText(/Add to (General|Growth|Design)/)).toBeNull();
    await userEvent.click(button);

    await waitFor(() => expect(add.called).toBe(1));
    expect(add.teamHeader).toBe(personalTeam.id);
    // The success toast comes after the step that would remember a team.
    await waitFor(() => expect(toastMocks.toast).toHaveBeenCalled());
    expect(getLastUsedTeam("org-1")).toBe(TEAM_B.id);
  });

  it("keeps one Add in a personal workspace with organizations on, adding to its default team", async () => {
    const personalTeam = { ...TEAM_A, id: "personal-default", isDefault: true };
    seedTeams([personalTeam], null, { isPersonal: true });
    const add = captureAddHeader();
    renderButton();

    const button = screen.getByRole("button", {
      name: "Add Test Agent to library",
    });
    await waitFor(() => expect(button).toHaveProperty("disabled", false));
    // A personal workspace has no teams to pick between.
    expect(
      screen.queryByRole("button", { name: "Change the team" }),
    ).toBeNull();
    await userEvent.click(button);

    await waitFor(() => expect(add.called).toBe(1));
    expect(add.teamHeader).toBe(personalTeam.id);
    // Nothing to remember: there was no choice. The success toast comes after
    // the step that would remember a team, so wait for it first.
    await waitFor(() => expect(toastMocks.toast).toHaveBeenCalled());
    expect(window.localStorage.getItem("create-surface-teams")).toBeNull();
  });

  it("hides Add in a personal workspace with organizations on once its default team has the workflow", async () => {
    const personalTeam = { ...TEAM_A, id: "personal-default", isDefault: true };
    seedTeams([personalTeam], null, { isPersonal: true });
    server.use(
      getGetV2ListLibraryAgentsMockHandler(
        getGetV2ListLibraryAgentsResponseMock({
          agents: [{ ...LIB_AGENT, team_id: personalTeam.id }],
        }),
      ),
    );
    renderButton();

    // Shown, waiting, while the Library list loads; gone once it shows the
    // workflow already there.
    expect(
      screen.getByRole("button", { name: "Add Test Agent to library" }),
    ).toBeDefined();
    await waitFor(() =>
      expect(
        screen.queryByRole("button", { name: "Add Test Agent to library" }),
      ).toBeNull(),
    );
  });

  it("renders the plain Add button with no caret for solo users", async () => {
    seedTeams([], null, { isPersonal: true });
    renderButton();

    const button = screen.getByRole("button", {
      name: "Add Test Agent to library",
    }) as HTMLButtonElement;
    await waitFor(() => expect(button.disabled).toBe(false));
    expect(
      screen.queryByRole("button", { name: "Change the team" }),
    ).toBeNull();
  });

  it("disables the Add button until the org/team store has loaded", () => {
    // Default beforeEach leaves isLoaded=false: a team member must not be able
    // to click the solo control (which adds to org context) during the load.
    renderButton();

    const button = screen.getByRole("button", {
      name: "Add Test Agent to library",
    }) as HTMLButtonElement;
    expect(button.disabled).toBe(true);
    expect(
      screen.queryByRole("button", { name: "Change the team" }),
    ).toBeNull();
  });

  it("keeps the picked team on the button when the add request fails", async () => {
    seedTeams([GENERAL, TEAM_A, TEAM_B]);
    let addCalls = 0;
    server.use(
      http.post("http://localhost:3000/api/proxy/api/library/agents", () => {
        addCalls += 1;
        return HttpResponse.json({ detail: "boom" }, { status: 500 });
      }),
    );

    renderButton();
    await pickTeam("Design");
    await userEvent.click(
      await screen.findByRole("button", { name: "Add Test Agent to Design" }),
    );

    await waitFor(() => expect(addCalls).toBe(1));
    await waitFor(() => expect(toastMocks.toast).toHaveBeenCalled());
    await screen.findByRole("button", { name: "Add Test Agent to Design" });
  });

  it("primary action adds to the last-used team via the X-Team-Id header", async () => {
    seedTeams([GENERAL, TEAM_A]);
    setLastUsedTeam("org-1", TEAM_A.id);
    const add = captureAddHeader();

    renderButton();
    const addButton = screen.getByRole("button", {
      name: "Add Test Agent to Growth",
    });
    await waitFor(() =>
      expect((addButton as HTMLButtonElement).disabled).toBe(false),
    );
    await userEvent.click(addButton);

    await waitFor(() => expect(add.called).toBe(1));
    expect(add.teamHeader).toBe(TEAM_A.id);
  });

  it("a pick changes the button, and only the press adds", async () => {
    seedTeams([GENERAL, TEAM_A, TEAM_B]);
    const add = captureAddHeader();

    renderButton();
    // No last-used yet, so the primary targets General.
    expect(
      screen.getByRole("button", { name: "Add Test Agent to General" }),
    ).toBeDefined();

    await pickTeam("Design");
    const addToDesign = await screen.findByRole("button", {
      name: "Add Test Agent to Design",
    });
    expect(getLastUsedTeam("org-1")).toBe(TEAM_B.id);
    expect(add.called).toBe(0);

    await userEvent.click(addToDesign);
    await waitFor(() => expect(add.called).toBe(1));
    expect(add.teamHeader).toBe(TEAM_B.id);
  });

  it("no longer offers the team that has just got the workflow", async () => {
    seedTeams([GENERAL, TEAM_A, TEAM_B]);
    setLastUsedTeam("org-1", TEAM_B.id);
    const inLibrary: LibraryAgent[] = [];
    server.use(
      getGetV2ListLibraryAgentsMockHandler(() =>
        getGetV2ListLibraryAgentsResponseMock({ agents: inLibrary }),
      ),
      getPostV2AddMarketplaceAgentMockHandler(() => {
        const added = { ...LIB_AGENT, team_id: TEAM_B.id };
        inLibrary.push(added);
        return added;
      }),
    );

    renderButton();
    const addToDesign = screen.getByRole("button", {
      name: "Add Test Agent to Design",
    });
    await waitFor(() => expect(addToDesign).toHaveProperty("disabled", false));
    await userEvent.click(addToDesign);

    await screen.findByRole("button", { name: "Add Test Agent to General" });
    fireEvent.click(screen.getByRole("button", { name: "Change the team" }));
    const rows = await screen.findAllByRole("radio");
    expect(rows.map((row) => row.querySelector("bdi")?.textContent)).toEqual([
      "General",
      "Growth",
    ]);
  });

  it("keeps the picked team when it has the workflow and the button adds elsewhere", async () => {
    seedTeams([GENERAL, TEAM_A, TEAM_B]);
    setLastUsedTeam("org-1", TEAM_B.id);
    server.use(
      getGetV2ListLibraryAgentsMockHandler(
        getGetV2ListLibraryAgentsResponseMock({
          agents: [{ ...LIB_AGENT, team_id: TEAM_B.id }],
        }),
      ),
    );
    const add = captureAddHeader();

    renderButton();
    await userEvent.click(
      await screen.findByRole("button", {
        name: "Add Test Agent to General",
      }),
    );

    await waitFor(() => expect(add.called).toBe(1));
    expect(add.teamHeader).toBe(GENERAL.id);
    await waitFor(() => expect(toastMocks.toast).toHaveBeenCalled());
    expect(getLastUsedTeam("org-1")).toBe(TEAM_B.id);
  });

  it.each([
    { role: "the owner", is_owner: true, offered: true },
    { role: "a member", is_owner: false, offered: false },
  ])(
    "offers $role the organization's own place: $offered",
    async ({ is_owner, offered }) => {
      useAuthStore.setState({ user: { id: "me" } as User });
      server.use(
        http.get("*/api/orgs/org-1/members", () =>
          HttpResponse.json([
            { id: "m-1", user_id: "me", is_owner, is_admin: false },
          ]),
        ),
      );
      seedTeams([GENERAL, TEAM_A]);
      const add = captureAddHeader();
      renderButton();
      await waitFor(() => expect(queryClient.isFetching()).toBe(0));

      fireEvent.click(screen.getByRole("button", { name: "Change the team" }));
      const rows = await screen.findAllByRole("radio");
      expect(rows.map((row) => row.querySelector("bdi")?.textContent)).toEqual([
        "General",
        "Growth",
        ...(offered ? ["Acme"] : []),
      ]);
      if (!offered) return;
      expect(rows[2].textContent).toContain("In no team.");

      fireEvent.click(rows[2]);
      await userEvent.click(
        await screen.findByRole("button", { name: "Add Test Agent to Acme" }),
      );
      await waitFor(() => expect(add.called).toBe(1));
      expect(add.teamHeader).toBeNull();
      await waitFor(() =>
        expect(toastMocks.toast).toHaveBeenCalledWith(
          expect.objectContaining({ title: "Added to your workflows" }),
        ),
      );
      // Used this once: the button still says General.
      expect(getLastUsedTeam("org-1")).toBeNull();
      expect(
        await screen.findByRole("button", {
          name: "Add Test Agent to General",
        }),
      ).toBeDefined();
    },
  );

  it.each([
    [
      "Design",
      false,
      "Only you can run it. It's deleted if you leave Design.",
      "Added to your workflows in Design",
    ],
    [
      "Customer onboarding and renewals, Europe",
      true,
      "Only you can run it. It's deleted if you leave this team.",
      "Added to your workflows in this team",
    ],
    [
      "General",
      false,
      "Only you can run it. It's deleted if you leave Acme.",
      "Added to your workflows in General",
    ],
    [
      "General",
      true,
      "Only you can run it.",
      "Added to your workflows in General",
    ],
  ])(
    "says whose the workflow is in %s, before and after, to the owner: %s",
    async (name, isOwner, line, title) => {
      captureAddHeader();
      useAuthStore.setState({ user: { id: "me" } as User });
      server.use(
        http.get("*/api/orgs/org-1/members", () =>
          HttpResponse.json([
            { id: "m-1", user_id: "me", is_owner: isOwner, is_admin: false },
          ]),
        ),
      );
      const picked = name === "General" ? GENERAL : { ...TEAM_B, name };
      setLastUsedTeam("org-1", picked.id);
      seedTeams([GENERAL, picked]);
      render(
        <AddToLibraryButton
          creatorSlug="creator"
          agentSlug="agent"
          agentName="Test Agent"
          agentGraphID="graph-1"
          hasLine
        />,
        { queryClient },
      );
      await waitFor(() => expect(queryClient.isFetching()).toBe(0));
      expect(screen.getByText(line)).toBeDefined();

      await userEvent.click(
        screen.getByRole("button", { name: `Add Test Agent to ${name}` }),
      );
      await waitFor(() => expect(toastMocks.toast).toHaveBeenCalled());
      const [message] = toastMocks.toast.mock.calls[0];
      expect(message.title).toBe(title);
      const { container } = render(message.description);
      expect(container.textContent).toMatch(
        new RegExp(`^${line.replaceAll(".", "\\.")}Open workflow`),
      );
    },
  );

  it.each([
    { has: "no team", inLibrary: [] },
    { has: "every team", inLibrary: [GENERAL.id, TEAM_A.id] },
  ])(
    "asks again whether the viewer may add company-wide when that can't be read and $has has the workflow",
    async ({ inLibrary }) => {
      useAuthStore.setState({ user: { id: "me" } as User });
      let status = 500;
      server.use(
        http.get("*/api/orgs/org-1/members", () =>
          HttpResponse.json(
            [{ id: "m-1", user_id: "me", is_owner: true, is_admin: false }],
            { status },
          ),
        ),
        getGetV2ListLibraryAgentsMockHandler(
          getGetV2ListLibraryAgentsResponseMock({
            agents: inLibrary.map((team_id) => ({
              ...LIB_AGENT,
              id: `lib-${team_id}`,
              team_id,
            })),
          }),
        ),
      );
      seedTeams([GENERAL, TEAM_A]);
      renderButton();

      const retry = await screen.findByRole("button", {
        name: "Couldn't check whether you can add it company-wide. Try again",
      });
      await waitFor(() => expect(queryClient.isFetching()).toBe(0));
      const add = screen.getByRole("button", {
        name: inLibrary.length
          ? "Add Test Agent to library"
          : "Add Test Agent to General",
      });
      expect(add).toHaveProperty("disabled", inLibrary.length > 0);

      status = 200;
      await userEvent.click(retry);
      // Only the viewer's role, once read, brings Acme.
      if (inLibrary.length) {
        const addToAcme = await screen.findByRole("button", {
          name: "Add Test Agent to Acme",
        });
        expect(addToAcme).toHaveProperty("disabled", false);
      } else {
        fireEvent.click(
          screen.getByRole("button", { name: "Change the team" }),
        );
        await screen.findByRole("radio", { name: /^Acme/ });
      }
      expect(screen.queryByText(/Try again$/)).toBeNull();
    },
  );

  it("adds nowhere while General is missing, as the teams then didn't load", async () => {
    seedTeams([TEAM_A, TEAM_B]);
    renderButton();

    await screen.findByRole("button", { name: /Try again$/ });
    await waitFor(() =>
      expect(
        queryClient.isFetching({
          queryKey: getGetV2ListLibraryAgentsQueryKey(),
        }),
      ).toBe(0),
    );
    expect(
      screen.getByRole("button", { name: "Add Test Agent to library" }),
    ).toHaveProperty("disabled", true);
    expect(
      screen.queryByRole("button", { name: "Change the team" }),
    ).toBeNull();
  });

  it("offers only destinations that do not already contain the graph", async () => {
    seedTeams([GENERAL, TEAM_A, TEAM_B], TEAM_A.id);
    server.use(
      getGetV2ListLibraryAgentsMockHandler(
        getGetV2ListLibraryAgentsResponseMock({
          agents: [
            { ...LIB_AGENT, id: "lib-general", team_id: GENERAL.id },
            { ...LIB_AGENT, id: "lib-a", team_id: TEAM_A.id },
          ],
        }),
      ),
    );

    renderButton();

    expect(
      await screen.findByRole("button", { name: "Add Test Agent to Design" }),
    ).toHaveProperty("disabled", false);
    fireEvent.click(screen.getByRole("button", { name: "Change the team" }));
    const rows = await screen.findAllByRole("radio");
    expect(rows.map((row) => row.querySelector("bdi")?.textContent)).toEqual([
      "Design",
    ]);
  });

  it("says the teams can't be loaded, also when the organization has the workflow, and keeps Try again's keys from the card behind it", async () => {
    seedTeams([]);
    server.use(
      getGetV2ListLibraryAgentsMockHandler(
        getGetV2ListLibraryAgentsResponseMock({ agents: [LIB_AGENT] }),
      ),
    );
    const openCard = vi.fn();
    render(
      <div onKeyDown={openCard} onClick={openCard}>
        <AddToLibraryButton
          creatorSlug="creator"
          agentSlug="agent"
          agentName="Test Agent"
          agentGraphID="graph-1"
        />
      </div>,
      { queryClient },
    );
    const add = screen.getByRole("button", {
      name: "Add Test Agent to library",
    });
    const queryKey = getGetV2ListLibraryAgentsQueryKey();
    await waitFor(() => expect(queryClient.isFetching({ queryKey })).toBe(0));
    const retry = screen.getByRole("button", { name: /Try again$/ });
    expect(add).toHaveProperty("disabled", true);

    const before = useOrgTeamStore.getState().teamRetries;
    act(() => retry.focus());
    await userEvent.keyboard("{Enter}");
    expect(useOrgTeamStore.getState().teamRetries).toBe(before + 1);
    expect(openCard).not.toHaveBeenCalled();
  });

  it.each([
    ["the only Add", "false"],
    ["Add to a team", "true"],
  ])(
    "keeps a press on what the plan switched off from the card behind it: %s",
    async (_what, picksTeam) => {
      vi.stubEnv("NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS", picksTeam);
      servePlan("ended");
      seedTeams([GENERAL, TEAM_A]);
      const openCard = vi.fn();
      render(
        <div onKeyDown={openCard} onClick={openCard}>
          <AddToLibraryButton
            creatorSlug="creator"
            agentSlug="agent"
            agentName="Test Agent"
            agentGraphID="graph-1"
          />
        </div>,
        { queryClient },
      );
      const off = await screen.findByTestId("read-only-reason");
      expect(
        screen.queryByRole("button", { name: "Change the team" }) !== null,
      ).toBe(picksTeam === "true");

      // The button itself takes no pointer: what is around it gets the press.
      fireEvent.click(off);
      act(() => off.focus());
      await userEvent.keyboard("{Enter} ");
      expect(openCard).not.toHaveBeenCalled();
    },
  );

  it("undoes an install with the returned destination scope after nav changes", async () => {
    seedTeams([GENERAL, TEAM_A, TEAM_B], TEAM_A.id);
    setLastUsedTeam("org-1", TEAM_B.id);
    const installedInB = {
      ...LIB_AGENT,
      id: "lib-b",
      team_id: TEAM_B.id,
    } as LibraryAgent;
    let deleteHeaders: {
      organization: string | null;
      team: string | null;
    } | null = null;
    server.use(
      getPostV2AddMarketplaceAgentMockHandler(installedInB),
      http.delete(
        "http://localhost:3000/api/proxy/api/library/agents/lib-b",
        ({ request }) => {
          deleteHeaders = {
            organization: request.headers.get(ORG_HEADER_NAME),
            team: request.headers.get(TEAM_HEADER_NAME),
          };
          return new HttpResponse(null, { status: 204 });
        },
      ),
    );

    renderButton();
    const addButton = await screen.findByRole("button", {
      name: "Add Test Agent to Design",
    });
    await waitFor(() =>
      expect((addButton as HTMLButtonElement).disabled).toBe(false),
    );
    await userEvent.click(addButton);
    await waitFor(() => expect(toastMocks.toast).toHaveBeenCalled());
    const addedToast = toastMocks.toast.mock.calls.find(
      ([options]) => options.title === "Added to your workflows in Design",
    )?.[0];
    expect(addedToast).toBeDefined();
    render(addedToast!.description);
    useOrgTeamStore.setState({ activeTeamID: null });
    await userEvent.click(await screen.findByRole("button", { name: "Undo" }));

    await waitFor(() =>
      expect(deleteHeaders).toEqual({
        organization: "org-1",
        team: TEAM_B.id,
      }),
    );
  });
});
