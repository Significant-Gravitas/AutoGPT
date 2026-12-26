import {
  budgetHandlers,
  renderChat,
} from "@/app/(platform)/copilot/__tests__/budget-helpers";
import {
  sessionHandler,
  TEST_BACKEND_BASE_URL,
  TEST_SESSION_ID,
} from "@/app/(platform)/copilot/__tests__/sse-helpers";
import { resetCopilotChatRegistry } from "@/app/(platform)/copilot/copilotChatRegistry";
import { useCopilotStreamStore } from "@/app/(platform)/copilot/copilotStreamStore";
import { useCopilotUIStore } from "@/app/(platform)/copilot/store";
import { getPostV2CreateSessionMockHandler200 } from "@/app/api/__generated__/endpoints/chat/chat.msw";
import {
  getGetHomeDashboardMockHandler200,
  getGetHomeDashboardResponseMock200,
} from "@/app/api/__generated__/endpoints/home/home.msw";
import type { DirectoryListRequest } from "@/app/api/__generated__/models/directoryListRequest";
import type { ExecutorMachine } from "@/app/api/__generated__/models/executorMachine";
import { server } from "@/mocks/mock-server";
import { useOrgTeamStore } from "@/services/org-team/store";
import { Key, storage } from "@/services/storage/local-storage";
import {
  assistantTextChunks,
  streamSseResponse,
} from "@/tests/integrations/copilot-sse";
import { focusManager, type QueryClient } from "@tanstack/react-query";
import { act, cleanup, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import { LAPTOP, STUDIO, WORKSTATION } from "./computers";

// The "Run on" row on the real new chat page, with one, two or no computers
// connected to the account.

const PROXY = "http://localhost:3000/api/proxy/api";
const EXECUTORS_URL = `${PROXY}/copilot/executors`;
const CREATE_CHAT_URL = `${PROXY}/chat/sessions`;
const EXECUTOR_STATUS_URL = `${PROXY}/copilot/sessions/:sessionId/executor`;
const STREAM_URL = `${TEST_BACKEND_BASE_URL}/api/chat/sessions/${TEST_SESSION_ID}/stream`;
const CHECK_INTERVAL_MS = 3_000;
const PROJECTS_PATH = "/Users/ada/Projects";
const ROOM_LEFT = {
  tier: "PRO",
  daily: null,
  weekly: null,
  reset_cost: 0,
  state: "ok",
  limiting_window: null,
  resets_at: null,
} as const;

const flags = vi.hoisted(() => ({ localPC: true }));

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

vi.mock("@/app/(platform)/copilot/helpers", async (importActual) => {
  const actual =
    await importActual<typeof import("@/app/(platform)/copilot/helpers")>();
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
  function isOn(flag: string) {
    return flag === actual.Flag.LOCAL_PC_EXECUTOR && flags.localPC;
  }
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

let connected: ExecutorMachine[] = [WORKSTATION];
let client: QueryClient;

function newUser() {
  return userEvent.setup({ advanceTimers: vi.advanceTimersByTime });
}

type User = ReturnType<typeof newUser>;

function renderPage() {
  client = renderChat("").queryClient;
}

async function nextCheck() {
  await act(async () => {
    await vi.advanceTimersByTimeAsync(CHECK_INTERVAL_MS);
  });
}

function runOn(name: string) {
  return screen.findByRole("button", { name: `Run on: ${name}` });
}

async function openTheMenu(user: User, current = "Cloud") {
  await user.click(await runOn(current));
  return screen.findByRole("menu");
}

function menuEntries() {
  return screen
    .getAllByRole("menuitemradio")
    .map((item) => item.getAttribute("aria-label") ?? item.textContent);
}

async function chooseComputer(user: User, name: string, current = "Cloud") {
  await openTheMenu(user, current);
  await user.click(await screen.findByRole("menuitemradio", { name }));
}

async function chooseTheProjectsFolder(user: User, computer: string) {
  await screen.findByRole("dialog", {
    name: `Choose a Folder on ${computer}`,
  });
  // The chooser opens in the Projects folder, the computer's first.
  await waitFor(() =>
    expect(
      screen.getByRole("button", { name: "Use This Folder" }),
    ).toHaveProperty("disabled", false),
  );
  await user.click(screen.getByRole("button", { name: "Use This Folder" }));
  await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
}

function chosenTarget() {
  return useCopilotUIStore.getState().newChatExecutionTarget;
}

beforeEach(() => {
  vi.useFakeTimers({ shouldAdvanceTime: true });
  focusManager.setFocused(true);
  flags.localPC = true;
  connected = [WORKSTATION];
  resetCopilotChatRegistry();
  useCopilotStreamStore.getState().resetAll();
  sessionStorage.clear();
  useCopilotUIStore.getState().resetNewChatExecutionTarget();
  // A new chat waits for a loaded organization to start in.
  useOrgTeamStore.setState({ activeOrgID: "org-1", isLoaded: true });
  storage.set(Key.COPILOT_LOCAL_PC_WARNING_ACKED, "user-1");
  server.use(
    ...budgetHandlers({ usage: ROOM_LEFT }),
    getGetHomeDashboardMockHandler200(
      getGetHomeDashboardResponseMock200({
        timezone: "UTC",
        attention: [],
        active_tasks: [],
        upcoming_tasks: [],
        agents: [],
      }),
    ),
    http.get(EXECUTORS_URL, () => HttpResponse.json({ executors: connected })),
    http.post(`${EXECUTORS_URL}/:machineID/directories`, async (info) => {
      const body = (await info.request.json()) as DirectoryListRequest;
      const opened = body.directory_ref === "projects-ref";
      const projects = {
        directory_ref: "projects-ref",
        name: "Projects",
        path: PROJECTS_PATH,
      };
      return HttpResponse.json({
        connection_id: body.expected_connection_id,
        browse_id: `browse-${info.params.machineID}`,
        current: opened ? projects : null,
        parent_ref: null,
        entries: opened ? [] : [projects],
        next_cursor: null,
        truncated: false,
        expires_at: 1,
      });
    }),
  );
});

afterEach(() => {
  cleanup();
  client?.clear();
  focusManager.setFocused(undefined);
  vi.useRealTimers();
  storage.clean(Key.COPILOT_LOCAL_PC_WARNING_ACKED);
  useCopilotUIStore.getState().resetNewChatExecutionTarget();
});

describe("the Run on row on the new chat page", () => {
  test("sits under the composer, says Cloud, and offers to connect a first computer", async () => {
    connected = [];
    const user = newUser();
    renderPage();

    const trigger = await runOn("Cloud");
    const input = screen.getByLabelText(/chat message input/i);
    expect(
      input.compareDocumentPosition(trigger) & Node.DOCUMENT_POSITION_FOLLOWING,
    ).toBeTruthy();
    expect(
      screen.queryByRole("button", { name: /^(Choose folder|Folder: )/ }),
    ).toBeNull();

    await openTheMenu(user);
    await waitFor(() =>
      expect(screen.queryByText("Looking for your computers…")).toBeNull(),
    );
    expect(menuEntries()).toEqual(["Cloud"]);
    expect(
      screen
        .getByRole("menuitemradio", { name: "Cloud" })
        .getAttribute("aria-checked"),
    ).toBe("true");
    await user.click(
      screen.getByRole("menuitem", { name: "Connect a computer" }),
    );

    await screen.findByRole("dialog", { name: "Run Chats on a Computer" });
    expect(
      screen.getByRole("region", { name: "Connect a Computer" }),
    ).toBeDefined();
    expect(chosenTarget()).toEqual({ kind: "cloud" });
  });

  test("lists one connected computer by name", async () => {
    const user = newUser();
    renderPage();

    await openTheMenu(user);

    await screen.findByRole("menuitemradio", { name: "Workstation, Windows" });
    expect(menuEntries()).toEqual(["Cloud", "Workstation, Windows"]);
    expect(
      screen.getByRole("menuitem", { name: "Connect another computer" }),
    ).toBeDefined();
  });

  test("runs the chat on the computer and in the folder chosen, of two", async () => {
    connected = [WORKSTATION, LAPTOP];
    const sent = vi.fn();
    server.use(
      http.post(CREATE_CHAT_URL, async ({ request }) => {
        sent(await request.json());
        return undefined;
      }),
      getPostV2CreateSessionMockHandler200({
        id: TEST_SESSION_ID,
        created_at: "2026-11-17T00:00:00Z",
        user_id: "user-1",
      }),
      sessionHandler({ metadata: { dry_run: false, builder_graph_id: null } }),
      http.get(EXECUTOR_STATUS_URL, () =>
        HttpResponse.json({ kind: "none", computer_use_consent: "pending" }),
      ),
      http.post(STREAM_URL, ({ request }) =>
        streamSseResponse(assistantTextChunks("On it."), {
          abortSignal: request.signal,
        }),
      ),
    );
    const user = newUser();
    renderPage();

    await openTheMenu(user);
    await screen.findByRole("menuitemradio", { name: "Laptop, macOS" });
    expect(menuEntries()).toEqual([
      "Cloud",
      "Workstation, Windows",
      "Laptop, macOS",
    ]);
    await user.click(
      screen.getByRole("menuitemradio", { name: "Laptop, macOS" }),
    );
    await chooseTheProjectsFolder(user, "Laptop");

    expect(await runOn("Laptop")).toBeDefined();
    const folder = screen.getByRole("button", {
      name: `Folder: ${PROJECTS_PATH}. Change folder`,
    });
    expect(folder.textContent).toBe("Projects");
    expect(folder.getAttribute("title")).toBe(PROJECTS_PATH);

    const input = screen.getByLabelText(/chat message input/i);
    await user.type(input, "Tidy my Projects folder");
    await user.click(screen.getByRole("button", { name: /^submit$/i }));

    await waitFor(() => expect(sent).toHaveBeenCalledOnce());
    expect(sent.mock.calls[0][0]).toMatchObject({
      execution_target: {
        kind: "local",
        machine_id: LAPTOP.machine_id,
        expected_connection_id: LAPTOP.connection_id,
        browse_id: `browse-${LAPTOP.machine_id}`,
        directory_ref: "projects-ref",
      },
    });
  });

  test("switches to another computer in one click, and keeps the folder when the same one is chosen again", async () => {
    connected = [WORKSTATION, LAPTOP];
    const user = newUser();
    renderPage();
    await chooseComputer(user, "Workstation, Windows");
    await chooseTheProjectsFolder(user, "Workstation");

    // The same computer again: nothing to choose, so nothing opens.
    await chooseComputer(user, "Workstation, Windows", "Workstation");
    await waitFor(() => expect(screen.queryByRole("menu")).toBeNull());
    expect(screen.queryByRole("dialog")).toBeNull();
    expect(chosenTarget()).toMatchObject({
      machineID: WORKSTATION.machine_id,
      directoryRef: "projects-ref",
    });

    await chooseComputer(user, "Laptop, macOS", "Workstation");

    // A folder belongs to its computer, so the other one's is asked for.
    await screen.findByRole("dialog", { name: "Choose a Folder on Laptop" });
    expect(chosenTarget()).toEqual({
      kind: "local",
      machineID: LAPTOP.machine_id,
      machineLabel: "Laptop",
      connectionID: LAPTOP.connection_id,
      browseID: null,
      directoryRef: null,
      displayPath: null,
    });
    await chooseTheProjectsFolder(user, "Laptop");
    expect(await runOn("Laptop")).toBeDefined();
  });

  test("shows a computer that connects, and drops one that goes, while the menu is open", async () => {
    const user = newUser();
    renderPage();
    await openTheMenu(user);
    await screen.findByRole("menuitemradio", { name: "Workstation, Windows" });

    connected = [WORKSTATION, LAPTOP];
    await nextCheck();
    await screen.findByRole("menuitemradio", { name: "Laptop, macOS" });

    connected = [LAPTOP];
    await nextCheck();
    await waitFor(() =>
      expect(menuEntries()).toEqual(["Cloud", "Laptop, macOS"]),
    );
  });

  test("keeps the chosen computer when it goes offline, and asks for the folder again when it is back", async () => {
    connected = [WORKSTATION, LAPTOP];
    const user = newUser();
    renderPage();
    await chooseComputer(user, "Laptop, macOS");
    await chooseTheProjectsFolder(user, "Laptop");

    connected = [WORKSTATION];
    await openTheMenu(user, "Laptop");
    // The list in hand is still fresh when the menu opens, so the next
    // check is what finds the computer gone.
    await nextCheck();

    const offline = await screen.findByRole("menuitemradio", {
      name: "Laptop, offline",
    });
    expect(offline.getAttribute("aria-disabled")).toBe("true");
    expect(offline.getAttribute("aria-checked")).toBe("true");
    expect(
      await screen.findByText(
        "Laptop is offline. Reconnect it, or choose another computer under Run on.",
      ),
    ).toBeDefined();
    expect(chosenTarget()).toMatchObject({
      machineID: LAPTOP.machine_id,
      connectionID: null,
      directoryRef: null,
    });

    connected = [WORKSTATION, { ...LAPTOP, connection_id: "connection-2b" }];
    await nextCheck();

    expect(
      await screen.findByText("Laptop reconnected. Choose the folder again."),
    ).toBeDefined();
    expect(chosenTarget()).toMatchObject({
      machineID: LAPTOP.machine_id,
      connectionID: "connection-2b",
      directoryRef: null,
    });
  });

  test("offers a computer that connects while the setup steps are open", async () => {
    const user = newUser();
    renderPage();
    await openTheMenu(user);
    await user.click(
      await screen.findByRole("menuitem", {
        name: "Connect another computer",
      }),
    );
    await screen.findByRole("dialog", { name: "Connect Another Computer" });

    connected = [WORKSTATION, LAPTOP];
    await user.click(screen.getByRole("button", { name: "Check Again" }));

    const notice = await screen.findByText("Laptop · macOS connected.");
    // Read out as it arrives: the region was there, empty, all along.
    expect(notice.getAttribute("role")).toBe("status");
    await user.click(screen.getByRole("button", { name: "Use Laptop" }));

    await screen.findByRole("dialog", { name: "Choose a Folder on Laptop" });
    expect(chosenTarget()).toMatchObject({ machineID: LAPTOP.machine_id });
  });

  test("names each computer when two connect at once", async () => {
    const user = newUser();
    renderPage();
    await openTheMenu(user);
    await user.click(
      await screen.findByRole("menuitem", {
        name: "Connect another computer",
      }),
    );
    await screen.findByRole("dialog", { name: "Connect Another Computer" });

    connected = [WORKSTATION, LAPTOP, STUDIO];
    await nextCheck();

    expect(
      await screen.findByText(
        "Laptop · macOS and Studio · macOS connected. Choose one under Run on.",
      ),
    ).toBeDefined();
    expect(screen.queryByRole("button", { name: /^Use / })).toBeNull();
  });

  test("tells apart two computers that share a name", async () => {
    connected = [
      WORKSTATION,
      {
        ...WORKSTATION,
        machine_id: LAPTOP.machine_id,
        connection_id: LAPTOP.connection_id,
      },
    ];
    const user = newUser();
    renderPage();
    await openTheMenu(user);

    await screen.findByRole("menuitemradio", {
      name: "Workstation · ID 1c49dced, Windows",
    });
    expect(menuEntries()).toEqual([
      "Cloud",
      "Workstation · ID 1c49dced, Windows",
      "Workstation · ID 36d78179, Windows",
    ]);
    // What tells the two apart is an element of its own, which the row
    // keeps whole when it cuts a long name short.
    const first = screen.getByRole("menuitemradio", {
      name: "Workstation · ID 1c49dced, Windows",
    });
    const idNote = within(first).getByText("· ID 1c49dced");
    expect(idNote.className).toContain("shrink-0");
    expect(within(first).getByText("Workstation").className).toContain(
      "truncate",
    );
    expect(
      screen.getByText(/^Some of your computers have the same name\./),
    ).toBeDefined();
  });

  test("works from the keyboard", async () => {
    connected = [WORKSTATION, LAPTOP];
    const user = newUser();
    renderPage();
    const trigger = await runOn("Cloud");

    trigger.focus();
    await user.keyboard("{Enter}");
    await screen.findByRole("menuitemradio", { name: "Laptop, macOS" });
    await waitFor(() =>
      expect(document.activeElement).toBe(
        screen.getByRole("menuitemradio", { name: "Cloud" }),
      ),
    );
    await user.keyboard("{ArrowDown}{ArrowDown}");
    expect(document.activeElement).toBe(
      screen.getByRole("menuitemradio", { name: "Laptop, macOS" }),
    );
    await user.keyboard("{ArrowDown}");
    expect(document.activeElement).toBe(
      screen.getByRole("menuitem", { name: "Connect another computer" }),
    );
    await user.keyboard("{Escape}");
    await waitFor(() => expect(screen.queryByRole("menu")).toBeNull());
    expect(document.activeElement).toBe(trigger);

    await user.keyboard("{Enter}");
    await screen.findByRole("menuitemradio", { name: "Laptop, macOS" });
    await user.keyboard("{ArrowDown}{ArrowDown}{Enter}");

    await screen.findByRole("dialog", { name: "Choose a Folder on Laptop" });
    expect(chosenTarget()).toMatchObject({ machineID: LAPTOP.machine_id });
  });

  test("is not on the page with the flag off", async () => {
    flags.localPC = false;
    renderPage();

    await screen.findByLabelText(/chat message input/i);

    expect(screen.queryByRole("button", { name: /^Run on:/ })).toBeNull();
    expect(
      screen.queryByRole("button", { name: /^(Choose folder|Folder: )/ }),
    ).toBeNull();
  });
});
