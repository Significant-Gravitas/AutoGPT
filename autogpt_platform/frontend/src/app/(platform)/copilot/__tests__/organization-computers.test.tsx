import type { ExecutorStatus } from "@/app/api/__generated__/models/executorStatus";
import {
  getGetHomeDashboardMockHandler200,
  getGetHomeDashboardResponseMock200,
} from "@/app/api/__generated__/endpoints/home/home.msw";
import { Toaster } from "@/components/molecules/Toast/toaster";
import { server } from "@/mocks/mock-server";
import {
  ORG_HEADER_NAME,
  TEAM_HEADER_NAME,
} from "@/services/org-team/header-names";
import { useOrgTeamStore } from "@/services/org-team/store";
import { Key, storage } from "@/services/storage/local-storage";
import {
  assistantTextChunks,
  streamSseResponse,
} from "@/tests/integrations/copilot-sse";
import {
  act,
  cleanup,
  render,
  screen,
  waitFor,
  within,
} from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import { LocalFolderPicker } from "../components/EmptySession/components/ExecutionTargetPicker/components/LocalFolderPicker/LocalFolderPicker";
import { CopilotTenantScopeProvider } from "../CopilotTenantScopeContext";
import { useCopilotUIStore } from "../store";
import { budgetHandlers, renderChat } from "./budget-helpers";
import {
  resetChatRuntimes,
  sessionDetail,
  TEST_BACKEND_BASE_URL,
  TEST_SESSION_ID,
} from "./sse-helpers";

// An organization that doesn't allow its members' own computers, or keeps Otto
// off their screens, on the real chat page. The server here goes by the
// organization of the chat, or, before there is one, by the one the request
// names, as the real one does.

const PROXY = "http://localhost:3000/api/proxy/api";
const CHATS = `${PROXY}/chat/sessions`;
const EXECUTORS = `${PROXY}/copilot/executors`;
const ACME = "org-acme";
const GLOBEX = "org-globex";
const FOLDER = "/home/ada/projects";
const MACHINE = {
  machine_id: "machine-1",
  connection_id: "connection-1",
  display_name: "Workstation",
  platform: "linux",
  arch: "x86_64",
  shim_version: "0.2.0",
  capabilities: ["files", "shell", "computer_use", "recording"],
};
// How long an open menu waits before it asks for the computers again.
const NEXT_LOOK_MS = 3_000;
const NOT_IN_ACME = "Acme doesn't allow members' own computers.";
const CHAT_NOT_IN_ACME =
  "Acme doesn't allow members' own computers, so this chat can't reach yours. An owner or admin can change that in the organization's settings.";
const NO_SCREENS_IN_ACME = "Acme doesn't let Otto use members' screens.";
const UNCHECKED =
  "Whether this organization allows members' own computers could not be checked just now. Try again.";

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

vi.mock("@/lib/auth/hooks/useAuth", () => ({
  useAuth: () => ({
    user: { id: "user-1", email: "ada@example.com" },
    isUserLoading: false,
    isLoggedIn: true,
  }),
}));

vi.mock("@/services/feature-flags/use-get-flag", async (importOriginal) => {
  const actual =
    await importOriginal<
      typeof import("@/services/feature-flags/use-get-flag")
    >();
  const isOn = (flag: string) =>
    flag === actual.Flag.LOCAL_PC_EXECUTOR ||
    flag === actual.Flag.WORKFLOW_RECORDING;
  return {
    ...actual,
    useGetFlag: isOn,
    useFlagStatus: (flag: string) => ({
      enabled: isOn(flag),
      ready: true,
      answered: true,
    }),
  };
});

type Rule = "allows it" | "no computers" | "no screens" | "can't be read";

// What Acme says; no other organization restricts anybody.
let acme: Rule = "allows it";
let chatOrganization = ACME;
// What they answered in the pop-up of the chat that is open.
let answer: "pending" | "denied" = "pending";
let started: string[] = [];

function ruleOf(organization: string | null): Rule {
  return organization === ACME ? acme : "allows it";
}

function refused(rule: Rule, inChat = false) {
  const isUnread = rule === "can't be read";
  return HttpResponse.json(
    {
      detail: isUnread
        ? { code: "local_pc_organization_unchecked", message: UNCHECKED }
        : {
            code: "local_pc_off_in_organization",
            message: inChat ? CHAT_NOT_IN_ACME : NOT_IN_ACME,
          },
    },
    { status: isUnread ? 503 : 403 },
  );
}

function isRefused(rule: Rule) {
  return rule === "no computers" || rule === "can't be read";
}

function computerStatus(rule: Rule): ExecutorStatus {
  if (rule === "no computers") {
    return {
      kind: "none",
      computer_use_consent: "pending",
      organization_refusal: {
        organization: "Acme",
        refuses: "computers",
        message: CHAT_NOT_IN_ACME,
      },
    };
  }
  const screen = rule === "allows it";
  return {
    kind: "shim",
    computer_use_consent: answer,
    platform: "linux",
    arch: "x86_64",
    allowed_root: FOLDER,
    machine_id: MACHINE.machine_id,
    capabilities: MACHINE.capabilities,
    computer_use_driver: screen ? "cua-driver 0.38.0" : null,
    computer_use_tools: screen ? ["click", "get_window_state"] : null,
    recording_channels: screen ? ["floor"] : null,
    recording_routes: screen ? ["extract_then_cloud"] : null,
    organization_refusal: screen
      ? null
      : {
          organization: "Acme",
          refuses: "screens",
          message: NO_SCREENS_IN_ACME,
        },
  };
}

function chat(kind: string) {
  return {
    ...sessionDetail(),
    organization_id: chatOrganization,
    metadata: {
      dry_run: false,
      builder_graph_id: null,
      execution_target:
        kind === "cloud"
          ? { kind: "cloud" as const }
          : {
              kind: "local" as const,
              machine_id: MACHINE.machine_id,
              allowed_root: FOLDER,
              revision: 1,
              folders: [{ folder_id: "f0", allowed_root: FOLDER }],
            },
    },
  };
}

beforeEach(() => {
  resetChatRuntimes();
  sessionStorage.clear();
  resetTarget();
  useOrgTeamStore.setState({ activeOrgID: ACME, isLoaded: true });
  storage.set(Key.COPILOT_LOCAL_PC_WARNING_ACKED, "user-1");
  acme = "allows it";
  chatOrganization = ACME;
  answer = "pending";
  started = [];
  server.use(
    http.get(`${CHATS}/${TEST_SESSION_ID}`, () =>
      HttpResponse.json(chat(started.at(-1) ?? "local")),
    ),
    http.post(CHATS, async ({ request }) => {
      const body = (await request.json()) as {
        execution_target?: { kind: string };
      };
      const kind = body.execution_target?.kind ?? "cloud";
      const rule = ruleOf(request.headers.get(ORG_HEADER_NAME));
      if (kind === "local" && isRefused(rule)) return refused(rule);
      started.push(kind);
      return HttpResponse.json(chat(kind));
    }),
    http.post(`${CHATS}/${TEST_SESSION_ID}/folders`, () => {
      const rule = ruleOf(chatOrganization);
      if (isRefused(rule)) return refused(rule, true);
      return HttpResponse.json({
        folders: [{ folder_id: "f0", allowed_root: FOLDER }],
      });
    }),
    http.get(EXECUTORS, ({ request }) => {
      const rule = ruleOf(request.headers.get(ORG_HEADER_NAME));
      if (rule === "can't be read") return refused(rule);
      return HttpResponse.json(
        rule === "no computers"
          ? {
              executors: [],
              organization_refusal: {
                organization: "Acme",
                refuses: "computers",
                message: NOT_IN_ACME,
              },
            }
          : { executors: [MACHINE] },
      );
    }),
    http.post(
      `${EXECUTORS}/${MACHINE.machine_id}/directories`,
      async ({ request }) => {
        const rule = ruleOf(request.headers.get(ORG_HEADER_NAME));
        if (isRefused(rule)) return refused(rule);
        const body = (await request.json()) as { directory_ref: string | null };
        const entry = {
          directory_ref: "projects",
          name: "projects",
          path: FOLDER,
        };
        return HttpResponse.json({
          connection_id: MACHINE.connection_id,
          browse_id: "browse-1",
          current: body.directory_ref ? entry : null,
          parent_ref: null,
          entries: body.directory_ref ? [] : [entry],
          truncated: false,
          expires_at: "2099-01-01T00:00:00Z",
        });
      },
    ),
    http.post(`${PROXY}/copilot/sessions/:sessionId/executor/consent`, () => {
      answer = "denied";
      return HttpResponse.json({ computer_use_consent: answer });
    }),
    http.get(`${PROXY}/copilot/sessions/:sessionId/executor`, () => {
      const rule = ruleOf(chatOrganization);
      return rule === "can't be read"
        ? refused(rule)
        : HttpResponse.json(computerStatus(rule));
    }),
    http.post(
      `${TEST_BACKEND_BASE_URL}/api/chat/sessions/${TEST_SESSION_ID}/stream`,
      ({ request }) => {
        const abortSignal = request.signal;
        const rule = ruleOf(chatOrganization);
        if (started.at(-1) === "cloud" || !isRefused(rule)) {
          return streamSseResponse(assistantTextChunks("On it."), {
            abortSignal,
          });
        }
        const errorText =
          rule === "can't be read"
            ? `[code:local_pc_organization_unchecked] ${UNCHECKED}`
            : `[code:local_pc_off_in_organization] ${CHAT_NOT_IN_ACME}`;
        return streamSseResponse(
          [
            { type: "start", messageId: "message-1" },
            { type: "error", errorText },
          ],
          { abortSignal },
        );
      },
    ),
    getGetHomeDashboardMockHandler200(
      getGetHomeDashboardResponseMock200({
        timezone: "UTC",
        attention: [],
        active_tasks: [],
        upcoming_tasks: [],
        agents: [],
      }),
    ),
    // Last, since the first handler that matches answers.
    ...budgetHandlers({
      usage: {
        tier: "PRO",
        daily: null,
        weekly: null,
        reset_cost: 0,
        state: "ok",
        limiting_window: null,
        resets_at: null,
      },
    }),
  );
});

afterEach(() => {
  vi.useRealTimers();
  cleanup();
  resetChatRuntimes();
  storage.clean(Key.COPILOT_LOCAL_PC_WARNING_ACKED);
  useOrgTeamStore.setState({ activeOrgID: null, isLoaded: false });
  resetTarget();
});

describe("choosing where a new chat runs", () => {
  test("where the organization doesn't allow it, one line stands in for the computers", async () => {
    acme = "no computers";
    const user = openTheNewChat();

    await openTheMenu(user);

    expect(await screen.findByText(NOT_IN_ACME)).toBeDefined();
    const menu = screen.getByRole("menu");
    expect(
      within(menu)
        .getAllByRole("menuitemradio")
        .map((item) => item.textContent),
    ).toEqual(["Cloud"]);
    // Neither of the two ways there are to connect one.
    expect(within(menu).queryAllByRole("menuitem")).toEqual([]);
  });

  test("what one organization says is not said in another", async () => {
    acme = "no computers";
    const user = openTheNewChat();
    await openTheMenu(user);
    await screen.findByText(NOT_IN_ACME);
    await user.keyboard("{Escape}");

    act(() => useOrgTeamStore.setState({ activeOrgID: GLOBEX }));
    await openTheMenu(user);

    expect(screen.queryByText(NOT_IN_ACME)).toBeNull();
    expect(
      await screen.findByRole("menuitemradio", { name: "Workstation, Linux" }),
    ).toBeDefined();
  });

  test("where that can't be checked it says so, and nothing about it being off", async () => {
    acme = "can't be read";
    const user = openTheNewChat();

    await openTheMenu(user);

    expect(
      await screen.findByText("Could not check your computers. Trying again…"),
    ).toBeDefined();
    expect(screen.queryByText(/doesn't allow/)).toBeNull();
  });

  test("a computer chosen before the switch went off starts no chat, and the message is kept", async () => {
    const user = openTheNewChat();
    await chooseTheFolder(user);
    acme = "no computers";

    await send(user, "Sort my invoices");

    expect(
      await screen.findByText("This chat can't run on your computer"),
    ).toBeDefined();
    expect(
      screen.getByText(
        `${NOT_IN_ACME} Send your message again to run it in the cloud.`,
      ),
    ).toBeDefined();
    expect(started).toEqual([]);
    expect(runsOn()).toBe("Run on: Cloud");
    expect(screen.getByRole("alert").textContent).toBe(NOT_IN_ACME);
    expect(composer()).toHaveProperty("value", "Sort my invoices");

    await user.click(screen.getByRole("button", { name: /^submit$/i }));

    await screen.findByText("On it.");
    expect(started).toEqual(["cloud"]);
  });

  test("what one organization said goes when another is opened", async () => {
    const user = openTheNewChat();
    await chooseTheFolder(user);
    acme = "no computers";
    await send(user, "Sort my invoices");
    await waitFor(() =>
      expect(screen.getByRole("alert").textContent).toBe(NOT_IN_ACME),
    );

    act(() => useOrgTeamStore.setState({ activeOrgID: GLOBEX }));

    await waitFor(() => expect(screen.queryByRole("alert")).toBeNull());
  });

  test("a computer chosen before is given up as soon as the menu says why", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    const user = openTheNewChat();
    await chooseTheFolder(user);
    acme = "no computers";

    await openTheMenu(user, "Workstation");
    // The list they chose from is too new to be asked for at once.
    await act(() => vi.advanceTimersByTimeAsync(NEXT_LOOK_MS));

    await waitFor(() =>
      expect(screen.getAllByText(NOT_IN_ACME)).toHaveLength(2),
    );
    await user.keyboard("{Escape}");
    await waitFor(() => expect(runsOn()).toBe("Run on: Cloud"));
    expect(screen.queryByRole("button", { name: /^Folder:/ })).toBeNull();
    expect(screen.getByRole("alert").textContent).toBe(NOT_IN_ACME);
  });

  test("a folder opened just after it went off says so as well", async () => {
    const user = openTheNewChat();
    await openTheMenu(user);
    await user.click(
      await screen.findByRole("menuitemradio", { name: "Workstation, Linux" }),
    );
    const dialog = await folderDialog();
    const folder = await within(dialog).findByRole("button", {
      name: "projects",
    });
    // The list of computers is still the one from before.
    server.use(
      http.post(`${EXECUTORS}/${MACHINE.machine_id}/directories`, () =>
        refused("no computers"),
      ),
    );

    await user.click(folder);

    expect(await within(dialog).findByText(NOT_IN_ACME)).toBeDefined();
  });

  test("an open folder dialog starts over when the chat's team changes", async () => {
    server.use(
      http.post(
        `${EXECUTORS}/${MACHINE.machine_id}/directories`,
        // Any other team's request falls through to the listing.
        ({ request }) =>
          request.headers.get(TEAM_HEADER_NAME) === "team-1"
            ? new HttpResponse(null, { status: 500 })
            : undefined,
      ),
    );
    const inTeam = (teamId: string) => (
      <CopilotTenantScopeProvider organizationId={ACME} teamId={teamId}>
        <LocalFolderPicker
          isOpen
          machines={[MACHINE]}
          selectedMachineID={MACHINE.machine_id}
          selectedMachineLabel={null}
          refusal={null}
          isLoadingMachines={false}
          isMachinesError={false}
          isRefreshingMachines={false}
          onOpenChange={vi.fn()}
          onRefreshMachines={vi.fn()}
          onSelectDirectory={vi.fn()}
          onStale={vi.fn()}
        />
      </CopilotTenantScopeProvider>
    );
    const { rerender } = render(inTeam("team-1"));
    const failed = "Could not load folders from this computer. Try again.";
    expect(await screen.findByText(failed)).toBeDefined();

    rerender(inTeam("team-2"));

    expect(
      await screen.findByRole("button", { name: "projects" }),
    ).toBeDefined();
    expect(screen.queryByText(failed)).toBeNull();
  });

  test("the steps to connect another give way to why when it goes off meanwhile", async () => {
    const user = openTheNewChat();
    await openTheMenu(user);
    await user.click(
      await screen.findByRole("menuitem", { name: "Connect another computer" }),
    );
    const steps = "Connect a Computer";
    const dialog = await screen.findByRole("dialog", {
      name: "Connect Another Computer",
    });
    expect(within(dialog).getByText(steps)).toBeDefined();
    acme = "no computers";

    const again = within(dialog).getByRole("button", { name: "Check Again" });
    await waitFor(() => expect(again).toHaveProperty("disabled", false));
    await user.click(again);

    expect(await within(dialog).findByText(NOT_IN_ACME)).toBeDefined();
    expect(within(dialog).queryByText(steps)).toBeNull();
  });

  test("a choice that couldn't be checked stands for the next try, and never runs in the cloud", async () => {
    const user = openTheNewChat();
    await chooseTheFolder(user);
    acme = "can't be read";

    await send(user, "Sort my invoices");

    expect(
      await screen.findByText("Couldn't check your organization's settings"),
    ).toBeDefined();
    expect(screen.getByText(UNCHECKED)).toBeDefined();
    expect(runsOn()).toBe("Run on: Workstation");
    expect(composer()).toHaveProperty("value", "Sort my invoices");

    acme = "allows it";
    await user.click(screen.getByRole("button", { name: /^submit$/i }));

    await screen.findByText("On it.");
    expect(started).toEqual(["local"]);
  });
});

describe("a chat that already runs on a computer", () => {
  test("says that the organization turned it off, and offers nothing that needs it", async () => {
    acme = "no computers";
    const user = openTheChat();

    await openTheDetails(user, "Local PC is off in Acme");

    expect(await screen.findByText(CHAT_NOT_IN_ACME)).toBeDefined();
    expect(screen.queryByText(/is offline/)).toBeNull();
    expect(screen.queryByRole("button", { name: "Add a folder" })).toBeNull();
    expect(screen.queryByText("Record workflow")).toBeNull();
    expect(screen.queryByText(NO_SCREENS_IN_ACME)).toBeNull();
    expect(popup()).toBeNull();
  });

  test("answers a message with why, not with a computer that isn't connected", async () => {
    const user = await openTheChatAndDeclineThePopup();
    acme = "no computers";

    await send(user, "Sort my invoices");

    expect(
      await screen.findByText("This chat can't reach your computer"),
    ).toBeDefined();
    expect(screen.getAllByText(CHAT_NOT_IN_ACME)).not.toEqual([]);
    expect(screen.queryByText(/not connected/)).toBeNull();
  });

  test("answers a message with that it couldn't be checked, where it couldn't", async () => {
    const user = await openTheChatAndDeclineThePopup();
    acme = "can't be read";

    await send(user, "Sort my invoices");

    expect(
      await screen.findByText("Couldn't check your organization's settings"),
    ).toBeDefined();
    expect(screen.getAllByText(UNCHECKED)).not.toEqual([]);
    expect(screen.queryByText(/doesn't allow/)).toBeNull();
  });

  test("with only the screens off, works in its folder and never opens the pop-up", async () => {
    acme = "no screens";
    const user = openTheChat();

    await openTheDetails(user, "Local PC connected: Linux x86_64");

    expect(await screen.findByText(NO_SCREENS_IN_ACME)).toBeDefined();
    expect(screen.queryByText(/^Computer control/)).toBeNull();
    expect(screen.queryByText(/^computer use:/)).toBeNull();
    expect(screen.getByRole("button", { name: "Add a folder" })).toBeDefined();
    expect(screen.queryByText("Record workflow")).toBeNull();
    expect(popup()).toBeNull();
  });

  test("allowed both, it asks in the pop-up as before", async () => {
    openTheChat();

    await waitFor(() => expect(popup()).not.toBeNull());
    expect(screen.getByText("Record workflow")).toBeDefined();
  });

  test("whose setting can't be read says that its status couldn't be", async () => {
    acme = "can't be read";
    const user = openTheChat();

    await openTheDetails(user, "Local PC status unavailable");

    expect(
      await screen.findByText(/could not be loaded. It will retry/),
    ).toBeDefined();
    expect(screen.queryByText(/doesn't allow/)).toBeNull();
  });

  test("goes by its own organization, not by the one that is open", async () => {
    chatOrganization = GLOBEX;
    acme = "no computers";
    const user = await openTheChatAndDeclineThePopup();

    await openTheDetails(user, "Local PC connected: Linux x86_64");
    await user.click(
      await screen.findByRole("button", { name: "Add a folder" }),
    );
    await pickTheFolder(user);

    expect(await screen.findByText("Folder added")).toBeDefined();
  });

  test("turned off while they pick another folder, says so there", async () => {
    acme = "no screens";
    const user = openTheChat();
    await openTheDetails(user, "Local PC connected: Linux x86_64");
    acme = "no computers";

    await user.click(
      await screen.findByRole("button", { name: "Add a folder" }),
    );

    const dialog = await folderDialog();
    expect(await within(dialog).findByText(NOT_IN_ACME)).toBeDefined();
    expect(within(dialog).queryByText(/Connect a Computer/)).toBeNull();
    expect(
      within(dialog).queryByRole("button", { name: "Use This Folder" }),
    ).toBeNull();
  });

  test("whose setting can't be read as a folder is added says that, not to check the computer", async () => {
    acme = "no screens";
    const user = openTheChat();
    await openTheDetails(user, "Local PC connected: Linux x86_64");
    await user.click(
      await screen.findByRole("button", { name: "Add a folder" }),
    );
    const dialog = await folderDialog();
    await user.click(
      await within(dialog).findByRole("button", { name: "projects" }),
    );
    const use = within(dialog).getByRole("button", { name: "Use This Folder" });
    await waitFor(() => expect(use).toHaveProperty("disabled", false));
    acme = "can't be read";

    await user.click(use);

    expect(await screen.findByText("Could not add the folder")).toBeDefined();
    expect(screen.getByText(UNCHECKED)).toBeDefined();
  });
});

type User = ReturnType<typeof userEvent.setup>;

function resetTarget() {
  useCopilotUIStore.setState({
    newChatExecutionTarget: { kind: "cloud" },
    isExecutionTargetPickerOpen: false,
    executionTargetError: null,
  });
}

function openTheNewChat() {
  renderChat("");
  render(<Toaster />);
  return userEvent.setup();
}

function openTheChat() {
  renderChat(`?sessionId=${TEST_SESSION_ID}`);
  render(<Toaster />);
  return userEvent.setup();
}

async function openTheChatAndDeclineThePopup() {
  const user = openTheChat();
  await user.click(
    await screen.findByRole("button", { name: "Not this time" }),
  );
  await waitFor(() => expect(popup()).toBeNull());
  return user;
}

function runsOn() {
  return screen
    .getByRole("button", { name: /^Run on:/ })
    .getAttribute("aria-label");
}

function composer() {
  return screen.getByLabelText(/chat message input/i);
}

function popup() {
  return screen.queryByRole("dialog", {
    name: "Otto is requesting computer access",
  });
}

function folderDialog() {
  return screen.findByRole("dialog", { name: /^Choose a Folder on/ });
}

async function openTheMenu(user: User, on = "Cloud") {
  await user.click(
    await screen.findByRole("button", { name: `Run on: ${on}` }),
  );
  await screen.findByRole("menu");
}

async function chooseTheFolder(user: User) {
  await openTheMenu(user);
  await user.click(
    await screen.findByRole("menuitemradio", { name: "Workstation, Linux" }),
  );
  await pickTheFolder(user);
}

async function pickTheFolder(user: User) {
  const dialog = await folderDialog();
  await user.click(
    await within(dialog).findByRole("button", { name: "projects" }),
  );
  const use = within(dialog).getByRole("button", { name: "Use This Folder" });
  await waitFor(() => expect(use).toHaveProperty("disabled", false));
  await user.click(use);
  await waitFor(() =>
    expect(
      screen.queryByRole("dialog", { name: /^Choose a Folder on/ }),
    ).toBeNull(),
  );
}

async function openTheDetails(user: User, chip: string) {
  await user.click(
    await screen.findByRole("button", {
      name: `${chip}. Open Local PC details`,
    }),
  );
}

async function send(user: User, message: string) {
  await waitFor(() => expect(composer()).toHaveProperty("disabled", false));
  await user.type(composer(), message);
  await user.click(screen.getByRole("button", { name: /^submit$/i }));
}
