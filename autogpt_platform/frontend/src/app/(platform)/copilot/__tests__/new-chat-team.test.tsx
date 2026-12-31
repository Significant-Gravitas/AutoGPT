import {
  getGetV2ListChatTransportsMockHandler200,
  getPostV2CreateSessionResponseMock200,
} from "@/app/api/__generated__/endpoints/chat/chat.msw";
import { getGetExpertQueryKey } from "@/app/api/__generated__/endpoints/experts/experts";
import type { ChatTransportsResponse } from "@/app/api/__generated__/models/chatTransportsResponse";
import { makeDashboard } from "@/app/(platform)/home/__tests__/heldItems";
import { server } from "@/mocks/mock-server";
import { setLastUsedTeam } from "@/components/contextual/TeamPicker/helpers";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import type { User } from "@/lib/auth/types";
import { useOrgTeamStore, type Org } from "@/services/org-team/store";
import {
  assistantTextChunks,
  copilotStreamHandler,
} from "@/tests/integrations/copilot-sse";
import {
  act,
  cleanup,
  fireEvent,
  screen,
  waitFor,
  within,
} from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse, type ResponseResolver } from "msw";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { CopilotChatHost } from "../CopilotChatHost";
import { FLOATING_CONTROLS_BAND_ID } from "../helpers/floatingControlsBand";
import { useCopilotStreamStore } from "../copilotStreamStore";
import { useCopilotUIStore } from "../store";
import {
  createTestQueryClient,
  renderHost,
  resetChatRuntimes,
  TEST_BACKEND_BASE_URL,
  TEST_SESSION_ID,
  typeAndSend,
} from "./sse-helpers";

vi.mock("@/services/environment", async (importActual) => {
  const actual = await importActual<typeof import("@/services/environment")>();
  return {
    ...actual,
    environment: {
      ...actual.environment,
      getAGPTServerBaseUrl: () => TEST_BACKEND_BASE_URL,
    },
  };
});

vi.mock("../helpers", async (importActual) => {
  const actual = await importActual<typeof import("../helpers")>();
  return {
    ...actual,
    getCopilotAuthHeaders: async () => ({ "x-test-auth": "yes" }),
  };
});

// The page reads a link's place through Next, and the rest through nuqs.
const address = vi.hoisted(() => ({ search: "" }));
const router = vi.hoisted(() => ({ push: vi.fn(), replace: vi.fn() }));
vi.mock("next/navigation", () => ({
  useRouter: () => router,
  usePathname: () => "/copilot",
  useSearchParams: () => new URLSearchParams(address.search),
  useParams: () => ({}),
}));

vi.mock("@/lib/auth/hooks/useAuth", () => ({
  useAuth: () => ({ isUserLoading: false, isLoggedIn: true }),
}));

vi.mock("@/services/feature-flags/use-get-flag", async (importActual) => {
  const actual =
    await importActual<
      typeof import("@/services/feature-flags/use-get-flag")
    >();
  return {
    ...actual,
    useGetFlag: (flag: string) => flag === actual.Flag.SHOW_ORG_SETTINGS,
    useFlagStatus: (flag: string) => ({
      enabled: flag === actual.Flag.SHOW_ORG_SETTINGS,
      ready: true,
      answered: true,
    }),
  };
});

function team(id: string, name: string, isDefault = false) {
  return {
    id,
    name,
    slug: name.toLowerCase(),
    isDefault,
    joinPolicy: "OPEN",
    orgId: "org-1",
  };
}

function organization(id: string, name: string, isPersonal = false) {
  return { id, name, slug: id, avatarUrl: null, isPersonal, memberCount: 3 };
}

const TEAMS = [
  team("team-home", "General", true),
  team("team-b", "Research"),
  team("team-c", "Finance"),
];

const MARIA = {
  id: "3f8b0f7e-9f30-4a3b-a6a1-000000000002",
  name: "Maria",
  role: "Bookkeeper",
  avatar_url: null,
  is_archived: false,
};

const TRANSPORTS: ChatTransportsResponse = {
  transports: [
    {
      auth_provider: "platform",
      credential_id: null,
      label: "AutoGPT Platform",
      available: true,
      default: true,
    },
  ],
};

/** What the person is in Acme, and who may add its company-wide workflows. */
function workAs(
  role: "admin" | "member" | "unknown",
  companyWorkflowManagers?: Org["companyWorkflowManagers"],
) {
  useOrgTeamStore.setState((state) => ({
    orgs: state.orgs.map((org) => ({ ...org, companyWorkflowManagers })),
  }));
  useAuthStore.setState({ user: { id: "me" } as User });
  server.use(
    http.get("*/api/orgs/org-1/members", () =>
      HttpResponse.json(
        [
          {
            id: "m-1",
            user_id: "me",
            is_owner: false,
            is_admin: role === "admin",
          },
        ],
        { status: role === "unknown" ? 500 : 200 },
      ),
    ),
  );
}

const DESKTOP_WIDTH = window.innerWidth;

function setScreenWidth(width: number) {
  window.innerWidth = width;
  window.dispatchEvent(new Event("resize"));
}

// Reports what a test says is on screen; the environment has no layout.
// `box` is what the ratio is of: the page, or the box under the controls band.
let observers: { box: unknown; report: (ratio: number) => void }[] = [];

function reportVisibility(ratio: number, box: Element | null = null) {
  observers
    .filter((observer) => observer.box === box)
    .forEach(({ report }) => report(ratio));
}

class FakeIntersectionObserver {
  private entry;
  constructor(
    callback: IntersectionObserverCallback,
    options: IntersectionObserverInit = {},
  ) {
    this.entry = {
      box: options.root ?? null,
      report: (intersectionRatio: number) =>
        callback(
          [{ intersectionRatio } as IntersectionObserverEntry],
          this as unknown as IntersectionObserver,
        ),
    };
  }
  observe() {
    observers.push(this.entry);
  }
  disconnect() {
    observers = observers.filter((observer) => observer !== this.entry);
  }
}

// A request a test holds open, let go in teardown if the test fails first.
let releaseHeld = () => {};

function holdRequests() {
  return new Promise<void>((resolve) => {
    releaseHeld = resolve;
  });
}

let scopes: { org: string | null; team: string | null }[] = [];
let experts: unknown[] = [];

beforeEach(() => {
  scopes = [];
  experts = [];
  vi.stubGlobal("IntersectionObserver", FakeIntersectionObserver);
  resetChatRuntimes();
  useCopilotStreamStore.getState().resetAll();
  useCopilotUIStore.setState({ initialPrompt: null });
  window.localStorage.clear();
  useOrgTeamStore.setState({
    activeOrgID: "org-1",
    activeTeamID: null,
    orgs: [organization("org-1", "Acme"), organization("org-2", "Globex")],
    teams: TEAMS,
    listedTeamIDs: ["team-b", "team-c"],
    isLoaded: true,
  });
  server.use(
    http.get(/\/api\/proxy\/api\/home(?:\?.*)?$/, () =>
      HttpResponse.json(makeDashboard([])),
    ),
    http.get("*/api/experts/identities", () => HttpResponse.json([MARIA])),
    getGetV2ListChatTransportsMockHandler200(TRANSPORTS),
    http.post("*/api/chat/sessions", async ({ request }) => {
      const { expert_id } = (await request.json()) as { expert_id?: string };
      experts.push(expert_id);
      scopes.push({
        org: request.headers.get("X-Org-Id"),
        team: request.headers.get("X-Team-Id"),
      });
      return HttpResponse.json(
        getPostV2CreateSessionResponseMock200({ id: TEST_SESSION_ID }),
      );
    }),
    copilotStreamHandler({
      baseUrl: TEST_BACKEND_BASE_URL,
      sessionId: TEST_SESSION_ID,
      chunks: assistantTextChunks("On it."),
    }),
  );
});

afterEach(() => {
  releaseHeld();
  cleanup();
  address.search = "";
  useAuthStore.setState({ user: null });
  observers = [];
  setScreenWidth(DESKTOP_WIDTH);
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
  resetChatRuntimes();
  useCopilotStreamStore.getState().resetAll();
  useCopilotUIStore.setState({ initialPrompt: null });
});

function openLinkToAcme() {
  address.search = "?organizationId=org-1";
  renderHost({ newChat: true, searchParams: address.search });
}

function ownerLine() {
  return document.getElementById("chat-input-empty-owner")?.textContent;
}

function startingIn(name: string) {
  return { name: `Starting in ${name}. Change where this chat starts` };
}

async function openMenu(name: string) {
  fireEvent.click(await screen.findByRole("button", startingIn(name)));
  return await screen.findByRole("radiogroup", { name: "Start this chat in" });
}

function rowNames(list: HTMLElement) {
  return within(list)
    .getAllByRole("radio")
    .map((row) => row.querySelector("bdi")?.textContent);
}

describe("Otto's new chat", { timeout: 15_000 }, () => {
  it("leaves no second chip when a phone is turned with the drawer open", async () => {
    setScreenWidth(390);
    renderHost({ newChat: true });
    await screen.findByRole("button", startingIn("General"));
    const form = screen.getByLabelText("Chat message input").closest("form");
    if (!form) throw new Error("no composer");
    act(() => reportVisibility(0));
    fireEvent.click(within(form).getByRole("button", startingIn("General")));
    await screen.findByRole("dialog", { name: "Start this chat in" });

    act(() => setScreenWidth(1100));
    // Watching the greeting's chip again reports it, now in sight.
    act(() => reportVisibility(1));
    act(() => setScreenWidth(390));
    expect(
      within(form).queryByRole("button", {
        ...startingIn("General"),
        hidden: true,
      }),
    ).toBeNull();
  });

  it("creates the chat in the team picked for it", async () => {
    renderHost({ newChat: true });
    const list = await openMenu("General");
    expect(rowNames(list)).toEqual(["General", "Research", "Finance"]);
    fireEvent.click(within(list).getByRole("radio", { name: /^Research/ }));

    expect(
      await screen.findByRole("button", startingIn("Research")),
    ).toBeDefined();
    await waitFor(() =>
      expect(document.activeElement).toBe(
        screen.getByLabelText("Chat message input"),
      ),
    );
    await typeAndSend("plan the launch");

    await waitFor(() =>
      expect(scopes).toEqual([{ org: "org-1", team: "team-b" }]),
    );
  });

  it("starts a first visit in General", async () => {
    renderHost({ newChat: true });
    await screen.findByRole("button", startingIn("General"));
    await typeAndSend("plan the launch");

    await waitFor(() => expect(scopes).toHaveLength(1));
    expect(scopes[0].org).toBe("org-1");
    expect(scopes[0].team).toBe("team-home");
  });

  it.each([
    { picked: null, team: "General", id: "team-home" },
    { picked: "team-b", team: "Research", id: "team-b" },
  ])(
    "starts in $team from a link to the company, for somebody who may not add there",
    async ({ picked, team: name, id }) => {
      workAs("member");
      if (picked) setLastUsedTeam("org-1", picked);
      openLinkToAcme();

      await screen.findByRole("button", startingIn(name));
      expect(ownerLine()).toBe(
        `Workflows go to ${name}. Only you see this chat.`,
      );
      await typeAndSend("Plan the launch");
      await waitFor(() => expect(scopes).toEqual([{ org: "org-1", team: id }]));
    },
  );

  it.each([
    { who: "an admin", role: "admin" as const },
    {
      who: "a member where everybody may add there",
      role: "member" as const,
      managers: "MEMBERS" as const,
    },
  ])(
    "starts in the company's own place from a link to it, for $who",
    async ({ role, managers }) => {
      workAs(role, managers);
      openLinkToAcme();

      await waitFor(() =>
        expect(ownerLine()).toBe(
          "Workflows go to Acme. Only you see this chat.",
        ),
      );
      expect(screen.queryByRole("button", { name: /^Starting in/ })).toBeNull();
      await typeAndSend("Plan the launch");
      await waitFor(() =>
        expect(scopes).toEqual([{ org: "org-1", team: null }]),
      );
    },
  );

  it("starts in General when the picked team no longer exists", async () => {
    setLastUsedTeam("org-1", "team-gone");
    renderHost({ newChat: true });
    await screen.findByRole("button", startingIn("General"));
    await typeAndSend("plan the launch");

    await waitFor(() => expect(scopes).toHaveLength(1));
    expect(scopes[0].org).toBe("org-1");
    expect(scopes[0].team).toBe("team-home");
  });

  it("keeps the draft and sends nothing while the teams can't be loaded", async () => {
    setLastUsedTeam("org-1", "team-b");
    useOrgTeamStore.setState({ teams: [] });
    renderHost({ newChat: true });

    await screen.findByText("Couldn't load your teams.");
    expect(screen.queryByRole("button", { name: /^Starting in/ })).toBeNull();
    expect(screen.queryByRole("status", { name: "Loading teams" })).toBeNull();
    expect(ownerLine()).toBe("Only you see this chat.");
    const composer = screen.getByLabelText(
      "Chat message input",
    ) as HTMLTextAreaElement;
    expect(composer.disabled).toBe(false);
    fireEvent.change(composer, { target: { value: "plan the launch" } });
    fireEvent.keyDown(composer, { key: "Enter" });
    expect(composer.value).toBe("plan the launch");

    fireEvent.click(screen.getByRole("button", { name: "Try again" }));
    expect(useOrgTeamStore.getState().teamRetries).toBe(1);
    act(() => useOrgTeamStore.getState().setLoaded(false));
    await screen.findByRole("status", { name: "Loading teams" });
    act(() => {
      useOrgTeamStore.getState().setTeams(TEAMS);
      useOrgTeamStore.getState().setLoaded(true);
    });
    await screen.findByRole("button", startingIn("Research"));
    expect(scopes).toEqual([]);
    await waitFor(() => expect(composer.disabled).toBe(false));
    expect(composer.value).toBe("plan the launch");
    fireEvent.keyDown(composer, { key: "Enter" });
    await waitFor(() =>
      expect(scopes).toEqual([{ org: "org-1", team: "team-b" }]),
    );
  });

  it("keeps what was typed over a prompt from the address once the teams are back", async () => {
    useOrgTeamStore.setState({ teams: [] });
    window.history.replaceState({}, "", "/copilot#prompt=Original");
    renderHost({ newChat: true });

    await screen.findByText("Couldn't load your teams.");
    const composer = screen.getByLabelText(
      "Chat message input",
    ) as HTMLTextAreaElement;
    await waitFor(() => expect(composer.value).toBe("Original"));
    fireEvent.change(composer, { target: { value: "Original, my way" } });

    fireEvent.click(screen.getByRole("button", { name: "Try again" }));
    act(() => {
      useOrgTeamStore.getState().setTeams(TEAMS);
      useOrgTeamStore.getState().setLoaded(true);
    });
    await screen.findByRole("button", { name: /^Starting in/ });
    await waitFor(() => expect(composer.disabled).toBe(false));
    expect(composer.value).toBe("Original, my way");
    expect(scopes).toEqual([]);
  });

  it("starts a chat with an expert without the teams, as the expert has its own", async () => {
    const user = userEvent.setup();
    useOrgTeamStore.setState({ teams: [] });
    renderHost({ newChat: true });
    await screen.findByText("Couldn't load your teams.");

    await user.click(screen.getByRole("button", { name: /^Sending to Otto/ }));
    await user.click(await screen.findByRole("menuitem", { name: /^Maria/ }));
    await screen.findByRole("button", { name: /^Sending to Maria/ });
    expect(screen.queryByText("Couldn't load your teams.")).toBeNull();
    await typeAndSend("send the invoices");

    await waitFor(() => expect(scopes).toHaveLength(1));
    expect(scopes[0].org).toBe("org-1");
    expect(experts).toEqual([MARIA.id]);
  });

  it("waits for the teams when the address names no expert after all", async () => {
    useOrgTeamStore.setState({ teams: [] });
    renderHost({ newChat: true, searchParams: "?expertId=" });
    await screen.findByText("Couldn't load your teams.");
    await typeAndSend("send the invoices");

    expect(
      (screen.getByLabelText("Chat message input") as HTMLTextAreaElement)
        .value,
    ).toBe("send the invoices");
    expect(scopes).toEqual([]);
  });

  it("offers and sends no team in the person's own organization", async () => {
    useOrgTeamStore.setState({
      orgs: [organization("org-1", "Ada", true)],
      teams: [TEAMS[0]],
    });
    setLastUsedTeam("org-1", "team-b");
    renderHost({ newChat: true });
    await typeAndSend("plan the launch");

    await waitFor(() => expect(scopes).toHaveLength(1));
    expect(scopes[0].org).toBe("org-1");
    expect(scopes[0].team || null).toBeNull();
    expect(screen.queryByRole("button", { name: /^Starting in/ })).toBeNull();
  });

  it("sends nothing while the teams are loading, and then once", async () => {
    setLastUsedTeam("org-1", "team-b");
    renderHost({ newChat: true });
    await screen.findByRole("button", startingIn("Research"));
    const composer = screen.getByLabelText(
      "Chat message input",
    ) as HTMLTextAreaElement;
    await waitFor(() => expect(composer.disabled).toBe(false));
    fireEvent.change(composer, { target: { value: "plan the launch" } });
    act(() =>
      useOrgTeamStore.setState({ teams: [], isLoaded: false, isOrgOpen: true }),
    );
    await screen.findByRole("status", { name: "Loading teams" });
    expect(composer.disabled).toBe(true);
    fireEvent.keyDown(composer, { key: "Enter" });
    expect(composer.value).toBe("plan the launch");
    expect(scopes).toEqual([]);

    act(() => useOrgTeamStore.setState({ teams: TEAMS, isLoaded: true }));
    await screen.findByRole("button", startingIn("Research"));
    await waitFor(() => expect(composer.disabled).toBe(false));
    expect(composer.value).toBe("plan the launch");
    fireEvent.keyDown(composer, { key: "Enter" });
    await waitFor(() =>
      expect(scopes).toEqual([{ org: "org-1", team: "team-b" }]),
    );
  });

  it("says under each team who is in it, with a lock on a private one", async () => {
    useOrgTeamStore.setState({
      teams: [
        { ...TEAMS[0], memberCount: 12 },
        { ...TEAMS[1], memberCount: 1 },
        { ...TEAMS[2], memberCount: 3, joinPolicy: "PRIVATE" },
      ],
    });
    renderHost({ newChat: true });
    const list = await openMenu("General");
    const [general, research, finance] = within(list).getAllByRole("radio");

    expect(
      within(general).getByText("Everyone at Acme · 12 members"),
    ).toBeDefined();
    expect(within(research).getByText("1 member")).toBeDefined();
    expect(within(finance).getByText("Private · 3 members")).toBeDefined();
    expect(
      [general, research, finance].map(
        (row) => row.querySelector('[data-slot="team-private-mark"]') !== null,
      ),
    ).toEqual([false, false, true]);
  });

  it("offers General alone to someone in no other team", async () => {
    useOrgTeamStore.setState({ teams: [TEAMS[0]] });
    renderHost({ newChat: true });
    const rows = within(await openMenu("General")).getAllByRole("radio");

    expect(rows).toHaveLength(1);
    expect(rows[0].getAttribute("aria-checked")).toBe("true");
    expect(rows[0].textContent).toMatch(/^GGeneral/);
  });

  it("moves with the arrows, picks with Enter and closes with Escape", async () => {
    const user = userEvent.setup();
    renderHost({ newChat: true });
    const chip = await screen.findByRole("button", startingIn("General"));
    chip.focus();
    await user.keyboard("{Enter}");
    const list = await screen.findByRole("radiogroup");
    const [general, research, finance] = within(list).getAllByRole("radio");
    await waitFor(() => expect(document.activeElement).toBe(general));
    expect(general.getAttribute("aria-checked")).toBe("true");

    await user.keyboard("{ArrowDown}");
    expect(document.activeElement).toBe(research);
    expect(general.getAttribute("aria-checked")).toBe("true");
    await user.keyboard("{Escape}");
    await waitFor(() => expect(screen.queryByRole("radiogroup")).toBeNull());
    await waitFor(() => expect(document.activeElement).toBe(chip));

    await user.keyboard("{Enter}");
    await screen.findByRole("radiogroup");
    await user.keyboard("{ArrowUp}{Enter}");
    expect(finance.textContent).toContain("Finance");
    expect(
      await screen.findByRole("button", startingIn("Finance")),
    ).toBeDefined();
  });

  async function pickMaria(saved: ResponseResolver) {
    const user = userEvent.setup();
    server.use(http.get(`*/api/experts/${MARIA.id}`, saved));
    const queryClient = createTestQueryClient();
    // What the page has picked for Otto must not be said of the expert.
    setLastUsedTeam("org-1", "team-b");
    renderHost({ newChat: true, queryClient });
    await screen.findByRole("button", startingIn("Research"));
    await user.click(screen.getByRole("button", { name: /^Sending to Otto/ }));
    await user.click(await screen.findByRole("menuitem", { name: /^Maria/ }));
    await screen.findByRole("button", { name: /^Sending to Maria/ });
    expect(screen.queryByRole("button", { name: /^Starting in/ })).toBeNull();
    // The line reads the same while the answer is on its way as when it names
    // no place, so wait for the answer itself.
    await waitFor(() => {
      const [query] = queryClient.getQueryCache().findAll({
        predicate: ({ queryKey }) =>
          queryKey[0] === getGetExpertQueryKey(MARIA.id)[0],
      });
      expect(query.state.status).not.toBe("pending");
      expect(query.state.fetchStatus).toBe("idle");
    });
  }

  it.each([
    [
      "General",
      "team-home",
      "Workflows go to General. Only you see this chat.",
    ],
    [
      "another team",
      "team-c",
      "Workflows go to Finance. Only you see this chat.",
    ],
    [
      "no team, to an admin,",
      null,
      "Workflows go to Acme. Only you see this chat.",
    ],
  ])(
    "says where an expert saved in %s works, and offers no team",
    async (_, teamID, line) => {
      workAs("admin");
      await pickMaria(() =>
        HttpResponse.json({
          ...MARIA,
          organization_id: "org-1",
          team_id: teamID,
        }),
      );
      await waitFor(() => expect(ownerLine()).toBe(line));
    },
  );

  it.each([
    {
      who: "a member",
      role: "member" as const,
      line: "Only Acme's owner and admins can add company-wide workflows, so Maria can't save one here. Ask Otto in one of your teams.",
    },
    {
      who: "a member where everybody may add them",
      role: "member" as const,
      managers: "MEMBERS" as const,
      line: "Workflows go to Acme. Only you see this chat.",
    },
    {
      who: "somebody whose role can't be read",
      role: "unknown" as const,
      line: "Only you see this chat.",
    },
  ])(
    "says to $who what an expert for the whole company can save",
    async ({ role, managers, line }) => {
      workAs(role, managers);
      await pickMaria(() =>
        HttpResponse.json({
          ...MARIA,
          organization_id: "org-1",
          team_id: null,
        }),
      );
      await waitFor(() => expect(ownerLine()).toBe(line));
    },
  );

  it("claims no place for an expert it can't read, or one in a team the person isn't in", async () => {
    await pickMaria(() => HttpResponse.json({}, { status: 404 }));
    expect(ownerLine()).toBe("Only you see this chat.");
    cleanup();
    await pickMaria(() =>
      HttpResponse.json({
        ...MARIA,
        organization_id: "org-1",
        team_id: "team-secret",
      }),
    );
    expect(ownerLine()).toBe("Only you see this chat.");
  });

  it("says nothing of the open organization for an expert of the personal account", async () => {
    useOrgTeamStore.setState((state) => ({
      orgs: [...state.orgs, organization("org-me", "Ada", true)],
    }));
    await pickMaria(() =>
      HttpResponse.json({
        ...MARIA,
        organization_id: "org-me",
        team_id: "team-me",
      }),
    );
    await waitFor(() => expect(ownerLine()).toBeUndefined());
  });

  it("drops a team the person was taken out of while the menu is open", async () => {
    setLastUsedTeam("org-1", "team-b");
    renderHost({ newChat: true });
    const list = await openMenu("Research");
    act(() => useOrgTeamStore.getState().setTeams([TEAMS[0], TEAMS[2]]));

    expect(rowNames(list)).toEqual(["General", "Finance"]);
    fireEvent.keyDown(document.activeElement ?? list, { key: "Escape" });
    await screen.findByRole("button", startingIn("General"));
    await typeAndSend("plan the launch");
    await waitFor(() => expect(scopes).toHaveLength(1));
    expect(scopes[0].team).toBe("team-home");
  });

  it("closes the menu and shows the new organization's place on a switch", async () => {
    setLastUsedTeam("org-1", "team-b");
    setLastUsedTeam("org-2", "team-x");
    renderHost({ newChat: true });
    await openMenu("Research");
    act(() => useOrgTeamStore.getState().setActiveOrg("org-2"));

    await waitFor(() => expect(screen.queryByRole("radiogroup")).toBeNull());
    expect(screen.getByRole("status", { name: "Loading teams" })).toBeDefined();
    expect(
      (screen.getByLabelText("Chat message input") as HTMLTextAreaElement)
        .disabled,
    ).toBe(true);

    act(() => {
      const store = useOrgTeamStore.getState();
      store.setTeams([
        { ...team("team-general-2", "General", true), orgId: "org-2" },
        { ...team("team-x", "Platform"), orgId: "org-2" },
      ]);
      store.setLoaded(true);
    });
    await screen.findByRole("button", startingIn("Platform"));
    await typeAndSend("plan the launch");
    await waitFor(() =>
      expect(scopes).toEqual([{ org: "org-2", team: "team-x" }]),
    );
  });

  async function sendAndHoldCreate(answer: () => Response) {
    const held = holdRequests();
    server.use(
      http.post("*/api/chat/sessions", async ({ request }) => {
        scopes.push({
          org: request.headers.get("X-Org-Id"),
          team: request.headers.get("X-Team-Id"),
        });
        await held;
        return answer();
      }),
    );
    setLastUsedTeam("org-1", "team-b");
    renderHost({ newChat: true });
    await screen.findByRole("button", startingIn("Research"));
    await typeAndSend("plan the launch");
    await waitFor(() =>
      expect(scopes).toEqual([{ org: "org-1", team: "team-b" }]),
    );
  }

  const RESEARCH_LINE = "Workflows go to Research. Only you see this chat.";

  it("keeps the place a message was sent to while its chat is being created", async () => {
    await sendAndHoldCreate(() =>
      HttpResponse.json(
        getPostV2CreateSessionResponseMock200({ id: TEST_SESSION_ID }),
      ),
    );

    const chip = screen.getByRole("button", startingIn("Research"));
    expect(chip.hasAttribute("disabled")).toBe(true);
    fireEvent.click(chip);
    expect(screen.queryByRole("radiogroup")).toBeNull();
    const recipient = screen.getByRole("button", { name: /^Sending to Otto/ });
    expect(recipient.hasAttribute("disabled")).toBe(true);
    // Taken out of the team meanwhile, the person's pick reads as
    // General, which is not where the message went.
    act(() => useOrgTeamStore.getState().setTeams([TEAMS[0], TEAMS[2]]));
    expect(screen.queryByRole("button", startingIn("General"))).toBeNull();
    expect(ownerLine()).toBe("Only you see this chat.");
    act(() => useOrgTeamStore.getState().setTeams(TEAMS));
    expect(ownerLine()).toBe(RESEARCH_LINE);

    releaseHeld();
    await screen.findByText("On it.");
    expect(scopes).toHaveLength(1);
  });

  it("settles the place from the send, before the create goes out", async () => {
    const held = holdRequests();
    // The create waits for the list of AI connections.
    server.use(
      http.get("*/api/chat/transports", async () => {
        await held;
        return HttpResponse.json(TRANSPORTS);
      }),
    );
    setLastUsedTeam("org-1", "team-b");
    renderHost({ newChat: true });
    await screen.findByRole("button", startingIn("Research"));
    await typeAndSend("plan the launch");

    await waitFor(() =>
      expect(
        screen
          .getByRole("button", startingIn("Research"))
          .hasAttribute("disabled"),
      ).toBe(true),
    );
    expect(scopes).toEqual([]);
    releaseHeld();
    await waitFor(() =>
      expect(scopes).toEqual([{ org: "org-1", team: "team-b" }]),
    );
  });

  it("gives the message and the picker back when the chat can't be created", async () => {
    await sendAndHoldCreate(() =>
      HttpResponse.json({ detail: "down" }, { status: 422 }),
    );
    expect(ownerLine()).toBe(RESEARCH_LINE);

    releaseHeld();
    const composer = screen.getByLabelText(
      "Chat message input",
    ) as HTMLTextAreaElement;
    await waitFor(() => expect(composer.value).toBe("plan the launch"));
    await waitFor(() => expect(composer.disabled).toBe(false));
    const recipient = screen.getByRole("button", { name: /^Sending to Otto/ });
    expect(recipient.hasAttribute("disabled")).toBe(false);
    const list = await openMenu("Research");
    fireEvent.click(within(list).getByRole("radio", { name: /^Finance/ }));
    await screen.findByRole("button", startingIn("Finance"));
    expect(ownerLine()).toBe(
      "Workflows go to Finance. Only you see this chat.",
    );
    expect(composer.value).toBe("plan the launch");
  });

  it("searches and lists all of many teams", async () => {
    const user = userEvent.setup();
    const many = Array.from({ length: 11 }, (_, index) =>
      team(`team-${index}`, `Team ${String.fromCharCode(65 + index)}`),
    );
    useOrgTeamStore.setState({
      teams: [TEAMS[0], ...many],
      listedTeamIDs: ["team-3", "team-1"],
    });
    setLastUsedTeam("org-1", "team-10");
    renderHost({ newChat: true });
    const list = await openMenu("Team K");
    // The first five and the picked one.
    expect(rowNames(list)).toEqual([
      "General",
      "Team D",
      "Team B",
      "Team A",
      "Team C",
      "Team K",
    ]);

    const search = screen.getByRole("searchbox", { name: "Search 12 teams" });
    await user.type(search, "team h");
    expect(rowNames(list)).toEqual(["Team H"]);
    fireEvent.keyDown(search, { key: "Escape", isComposing: true });
    expect(screen.getByRole("radiogroup")).toBe(list);
    await user.keyboard("{ArrowDown}");
    expect(document.activeElement?.textContent).toContain("Team H");
    await user.clear(search);
    await user.type(search, "zzz");
    expect(screen.getByText("No team matches that search.")).toBeDefined();
    expect(within(list).queryAllByRole("radio")).toEqual([]);
    await user.clear(search);

    await user.click(screen.getByRole("button", { name: "All 12 teams" }));
    expect(rowNames(list)).toHaveLength(12);
    expect(document.activeElement?.textContent).toContain("Team E");
    expect(screen.queryByRole("button", { name: "All 12 teams" })).toBeNull();
  });

  it("keeps the chip in the composer while a phone's greeting is out of sight", async () => {
    setScreenWidth(390);
    renderHost({ newChat: true });
    await screen.findByRole("button", startingIn("General"));
    const form = screen.getByLabelText("Chat message input").closest("form");
    if (!form) throw new Error("no composer");
    expect(
      within(form).queryByRole("button", startingIn("General")),
    ).toBeNull();

    act(() => reportVisibility(0));
    fireEvent.click(within(form).getByRole("button", startingIn("General")));
    const drawer = await screen.findByRole("dialog", {
      name: "Start this chat in",
    });
    fireEvent.click(within(drawer).getByRole("radio", { name: /^Research/ }));
    expect(
      within(form).getByRole("button", {
        ...startingIn("Research"),
        hidden: true,
      }),
    ).toBeDefined();

    act(() => reportVisibility(1));
    await waitFor(() =>
      expect(
        within(form).queryByRole("button", {
          ...startingIn("Research"),
          hidden: true,
        }),
      ).toBeNull(),
    );
  });

  it.each([
    ["a phone", 390, 64],
    ["a tablet, where the controls have no band", 800, 0],
  ])(
    "counts the greeting's chip as out of sight under the band on %s",
    async (_, width, bandHeight) => {
      setScreenWidth(width);
      vi.spyOn(HTMLElement.prototype, "offsetHeight", "get").mockReturnValue(
        bandHeight,
      );
      renderHost({
        newChat: true,
        ui: (
          <div data-testid="page">
            <CopilotChatHost
              droppedFiles={[]}
              onDroppedFilesConsumed={() => {}}
            />
            <div id={FLOATING_CONTROLS_BAND_ID} />
          </div>
        ),
      });
      await screen.findByRole("button", startingIn("General"));
      act(() => reportVisibility(1));
      act(() => reportVisibility(0, screen.getByTestId("page")));

      const chips = screen.getAllByRole("button", startingIn("General"));
      expect(chips).toHaveLength(bandHeight ? 2 : 1);
    },
  );
});
