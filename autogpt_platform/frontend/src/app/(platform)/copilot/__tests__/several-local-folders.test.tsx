import { server } from "@/mocks/mock-server";
import { Toaster } from "@/components/molecules/Toast/toaster";
import {
  getGetHomeDashboardMockHandler200,
  getGetHomeDashboardResponseMock200,
} from "@/app/api/__generated__/endpoints/home/home.msw";
import { ORG_HEADER_NAME } from "@/services/org-team/header-names";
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
import { useCopilotUIStore } from "../store";
import { budgetHandlers, renderChat } from "./budget-helpers";
import {
  resetChatRuntimes,
  sessionDetail,
  TEST_BACKEND_BASE_URL,
  TEST_SESSION_ID,
} from "./sse-helpers";

// Several folders of the person's computer in one chat, on the real page:
// picking them for a new chat, and adding and removing them in a running one.
// The server here keeps the chat's folders, as the real one does.

const PROXY = "http://localhost:3000/api/proxy/api";
const CHATS = `${PROXY}/chat/sessions`;
const FOLDERS = `${CHATS}/${TEST_SESSION_ID}/folders`;
const EXECUTORS = `${PROXY}/copilot/executors`;
const MACHINE = {
  machine_id: "machine-1",
  connection_id: "connection-1",
  display_name: "Workstation",
  platform: "linux",
  arch: "x86_64",
  shim_version: "0.2.0",
  capabilities: ["files", "shell"],
};
const ON_THE_COMPUTER = ["app", "docs", "notes", "photos", "music"];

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
  const isLocalPC = (flag: string) => flag === actual.Flag.LOCAL_PC_EXECUTOR;
  return {
    ...actual,
    useGetFlag: isLocalPC,
    useFlagStatus: (flag: string) => ({
      enabled: isLocalPC(flag),
      ready: true,
      answered: true,
    }),
  };
});

// The chat's folders by name, the first one first.
let chatFolders: string[] = [];
let connected = true;
let started: Record<string, unknown>[] = [];
// The computer's: a pick works once, as `<browse id> <folder>`. One the person
// can't write to is refused when it is used, not when it is picked.
let picks = new Set<string>();
let readOnly: string[] = [];

function use(pick: { browse_id: string; directory_ref: string }) {
  const key = `${pick.browse_id} ${pick.directory_ref}`;
  if (!picks.has(key)) return "The directory reference is invalid or expired";
  if (readOnly.includes(pick.directory_ref)) return "You can't write to it.";
  picks.delete(key);
  return null;
}

function pathOf(name: string) {
  return `/home/ada/${name}`;
}

function listed() {
  return chatFolders.map((name, index) => ({
    folder_id: index === 0 ? "f0" : `f-${name}`,
    allowed_root: pathOf(name),
  }));
}

function chat() {
  return {
    ...sessionDetail(),
    metadata: {
      dry_run: false,
      builder_graph_id: null,
      execution_target: {
        kind: "local" as const,
        machine_id: MACHINE.machine_id,
        allowed_root: pathOf(chatFolders[0]),
        revision: 1,
        folders: listed(),
      },
    },
  };
}

beforeEach(() => {
  resetChatRuntimes();
  sessionStorage.clear();
  resetTarget();
  useOrgTeamStore.setState({ activeOrgID: "org-1", isLoaded: true });
  storage.set(Key.COPILOT_LOCAL_PC_WARNING_ACKED, "user-1");
  chatFolders = ["app"];
  connected = true;
  started = [];
  picks = new Set();
  readOnly = [];
  let browses = 0;
  server.use(
    http.get(`${CHATS}/${TEST_SESSION_ID}`, () => HttpResponse.json(chat())),
    http.post(CHATS, async ({ request }) => {
      const body = (await request.json()) as {
        execution_target: {
          browse_id: string;
          directory_ref: string;
          extra_directories?: { browse_id: string; directory_ref: string }[];
        };
      };
      started.push(body.execution_target);
      for (const folder of [
        body.execution_target,
        ...(body.execution_target.extra_directories ?? []),
      ]) {
        const message = use(folder);
        if (!message) continue;
        const refused_directory_ref = folder.directory_ref;
        return HttpResponse.json(
          { detail: { message, refused_directory_ref } },
          { status: 409 },
        );
      }
      chatFolders = [
        body.execution_target,
        ...(body.execution_target.extra_directories ?? []),
      ].map((folder) => folder.directory_ref);
      return HttpResponse.json(chat());
    }),
    http.post(FOLDERS, async ({ request }) => {
      const body = (await request.json()) as { directory_ref: string };
      chatFolders.push(body.directory_ref);
      return HttpResponse.json({ folders: listed() });
    }),
    http.delete(`${FOLDERS}/:folderId`, ({ params }) => {
      chatFolders = chatFolders.filter(
        (name) => `f-${name}` !== params.folderId,
      );
      return HttpResponse.json({ folders: listed() });
    }),
    http.get(EXECUTORS, () =>
      HttpResponse.json({ executors: connected ? [MACHINE] : [] }),
    ),
    http.post(`${EXECUTORS}/machine-1/directories`, async ({ request }) => {
      const body = (await request.json()) as {
        browse_id: string | null;
        directory_ref: string | null;
      };
      const browseID = body.browse_id ?? `browse-${(browses += 1)}`;
      const entry = (name: string) => {
        picks.add(`${browseID} ${name}`);
        return { directory_ref: name, name, path: pathOf(name) };
      };
      return HttpResponse.json({
        connection_id: MACHINE.connection_id,
        browse_id: browseID,
        current: body.directory_ref ? entry(body.directory_ref) : null,
        parent_ref: null,
        entries: body.directory_ref ? [] : ON_THE_COMPUTER.map(entry),
        truncated: false,
        expires_at: "2099-01-01T00:00:00Z",
      });
    }),
    http.get(`${PROXY}/copilot/sessions/:sessionId/executor`, () =>
      HttpResponse.json(
        connected
          ? {
              kind: "shim",
              platform: "linux",
              arch: "x86_64",
              allowed_root: pathOf(chatFolders[0]),
              capabilities: ["files", "shell"],
            }
          : { kind: "none", computer_use_consent: "pending" },
      ),
    ),
    http.post(
      `${TEST_BACKEND_BASE_URL}/api/chat/sessions/${TEST_SESSION_ID}/stream`,
      ({ request }) =>
        streamSseResponse(assistantTextChunks("On it."), {
          abortSignal: request.signal,
        }),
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
  cleanup();
  resetChatRuntimes();
  storage.clean(Key.COPILOT_LOCAL_PC_WARNING_ACKED);
  resetTarget();
});

describe("the folders of a running chat", () => {
  test("a folder that is added is listed with the first one", async () => {
    const user = await openTheChat();
    // One folder reads as it did before chats could have several.
    expect(foldersShown()).toEqual([]);
    expect(screen.getByText(pathOf("app"))).toBeDefined();

    await addAFolder(user, "docs");

    expect(await screen.findByText("Folder added")).toBeDefined();
    expect(
      screen.getByText("The expert can use it from your next message."),
    ).toBeDefined();
    await openTheDetails(user);
    await waitFor(() => expect(foldersShown()).toEqual(["app", "docs"]));
  });

  test("one of several is removed, and the first can't be", async () => {
    chatFolders = ["app", "docs", "notes"];
    const user = await openTheChat();
    expect(foldersShown()).toEqual(["app", "docs", "notes"]);
    expect(removeButton("app")).toBeNull();
    expect(
      screen.getByText(/Shell commands are not limited to these folders/),
    ).toBeDefined();

    await user.click(removeButton("docs")!);

    await waitFor(() => expect(foldersShown()).toEqual(["app", "notes"]));
  });

  test("a chat with four offers no more until one is removed", async () => {
    chatFolders = ["app", "docs", "notes", "photos"];
    const user = await openTheChat();
    expect(foldersShown()).toHaveLength(4);
    expect(addButton()).toBeNull();

    await user.click(removeButton("photos")!);

    await waitFor(() => expect(addButton()).not.toBeNull());
  });

  test.each([
    "That folder is already part of this chat",
    "Your computer isn't connected. Start AutoGPT on it and try again.",
  ])("a folder the server refuses is not listed: %s", async (reason) => {
    chatFolders = ["app", "docs"];
    server.use(
      http.post(FOLDERS, () =>
        HttpResponse.json({ detail: reason }, { status: 409 }),
      ),
    );
    const user = await openTheChat();

    await addAFolder(user, "docs");

    expect(await screen.findByText("Could not add the folder")).toBeDefined();
    expect(screen.getByText(reason)).toBeDefined();
    await openTheDetails(user);
    expect(foldersShown()).toEqual(["app", "docs"]);
    // They can try another at once.
    expect(addButton()).toHaveProperty("disabled", false);
  });

  test("a folder that can't be opened any more says so where it was picked", async () => {
    const user = await openTheChat();
    server.use(
      http.post(`${EXECUTORS}/machine-1/directories`, () =>
        HttpResponse.json(
          { detail: "The folder was moved or replaced" },
          { status: 409 },
        ),
      ),
    );

    await user.click(addButton()!);

    expect(await screen.findByText("Could not add the folder")).toBeDefined();
    expect(
      screen.getByText(
        "The computer or folder changed while you were browsing. Refresh and choose it again.",
      ),
    ).toBeDefined();
    await waitFor(() => expect(folderDialog()).toBeNull());
    expect(chatFolders).toEqual(["app"]);
  });

  test("a computer that went away keeps its folders in the list, and says how to get it back", async () => {
    chatFolders = ["app", "docs"];
    connected = false;
    await openTheChat("disconnected");

    expect(
      screen.getByText(/The Local PC selected for this chat is offline/),
    ).toBeDefined();
    expect(foldersShown()).toEqual(["app", "docs"]);
    expect(addButton()).toBeNull();
  });

  test("a computer that goes away while they browse says so", async () => {
    const user = await openTheChat();
    connected = false;

    await user.click(addButton()!);

    expect(
      await screen.findByText(/is offline\. Start it again/),
    ).toBeDefined();
    expect(
      screen.queryByRole("button", { name: "Use This Folder" }),
    ).toBeNull();
  });

  test("a folder that could not be removed is still listed", async () => {
    chatFolders = ["app", "docs"];
    server.use(
      http.delete(`${FOLDERS}/:folderId`, () =>
        HttpResponse.json({ detail: "Internal error" }, { status: 500 }),
      ),
    );
    const user = await openTheChat();

    await user.click(removeButton("docs")!);

    expect(
      await screen.findByText("Could not remove the folder"),
    ).toBeDefined();
    expect(screen.getByText("Try again in a moment.")).toBeDefined();
    expect(foldersShown()).toEqual(["app", "docs"]);
  });
});

describe("a running chat started from a project", () => {
  test("says which project, and which of its folders it started without", async () => {
    const started = chat();
    server.use(
      http.get(`${CHATS}/${TEST_SESSION_ID}`, () =>
        HttpResponse.json({
          ...started,
          metadata: {
            ...started.metadata,
            execution_target: {
              ...started.metadata.execution_target,
              project: {
                project_id: "p1",
                name: "Storefront",
                environments: [],
                missing_folders: ["/home/ada/web"],
              },
            },
          },
        }),
      ),
    );

    await openTheChat();

    expect(await screen.findByText("Storefront")).toBeDefined();
    expect(
      screen.getByText(/Folder not found on this computer: \/home\/ada\/web/),
    ).toBeDefined();
    expect(
      screen.queryByRole("button", {
        name: /^Save these folders as a project$/,
      }),
    ).toBeNull();
  });
});

describe("the folders of a new chat", () => {
  test("a chat started with three has all three, each picked on its own", async () => {
    const user = await startWith("app", "docs", "notes");

    await send(user, "Compare these");
    await screen.findByText("On it.");

    expect(started).toEqual([
      expect.objectContaining({
        kind: "local",
        machine_id: "machine-1",
        directory_ref: "app",
        extra_directories: [
          { browse_id: "browse-2", directory_ref: "docs" },
          { browse_id: "browse-3", directory_ref: "notes" },
        ],
      }),
    ]);
    await openTheDetails(user);
    expect(foldersShown()).toEqual(["app", "docs", "notes"]);
  });

  test("a fourth is the last, and one taken off again isn't sent", async () => {
    const user = await startWith("app", "docs", "notes", "photos");
    const another = { name: "Add a folder" };
    expect(screen.queryByRole("button", another)).toBeNull();

    await user.click(removeButton("notes")!);
    expect(screen.getByRole("button", another)).toBeDefined();
    await send(user, "Compare these");
    await screen.findByText("On it.");

    expect(chatFolders).toEqual(["app", "docs", "photos"]);
  });

  test("changing the first folder keeps the others, and lists none twice", async () => {
    const user = await startWith("app", "docs", "notes");

    await user.click(
      screen.getByRole("button", { name: /^Folder: .*Change folder$/ }),
    );
    await pick(user, "docs");
    await send(user, "Compare these");
    await screen.findByText("On it.");

    expect(chatFolders).toEqual(["docs", "notes"]);
  });

  test("a start refused for an added folder says which and why, and keeps every pick", async () => {
    const user = await startWith("app", "docs", "notes");
    readOnly = ["notes"];

    await send(user, "Compare these");

    expect(
      await screen.findByText("One of your folders can't be used"),
    ).toBeDefined();
    expect(screen.getAllByText("notes: You can't write to it.")).not.toEqual(
      [],
    );
    expect(folderDialog()).toBeNull();
    expect(
      screen.getByRole("button", { name: /^Folder: .*app\./ }),
    ).toBeDefined();
    expect(removeButton("docs")).not.toBeNull();
    expect(screen.getByLabelText(/chat message input/i)).toHaveProperty(
      "value",
      "Compare these",
    );

    // Taking that one off is all it needs.
    await user.click(removeButton("notes")!);
    await user.click(screen.getByRole("button", { name: /^submit$/i }));
    await screen.findByText("On it.");
    expect(chatFolders).toEqual(["app", "docs"]);
  });

  test("a refused start picks its folders again in the organization it was made in", async () => {
    const user = await startWith("app", "docs");
    readOnly = ["docs"];
    const askedIn: (string | null)[] = [];
    server.use(
      // They open another one while the chat is being made.
      http.post(CHATS, () => {
        useOrgTeamStore.setState({ activeOrgID: "org-2" });
      }),
      http.post(`${EXECUTORS}/machine-1/directories`, ({ request }) => {
        askedIn.push(request.headers.get(ORG_HEADER_NAME));
      }),
    );

    await send(user, "Compare these");

    expect(
      await screen.findByText("One of your folders can't be used"),
    ).toBeDefined();
    expect(new Set(askedIn)).toEqual(new Set(["org-1"]));
  });

  test("a start refused for the first folder asks for another, and keeps the added ones", async () => {
    const user = await startWith("app", "docs", "notes");
    readOnly = ["app"];

    await send(user, "Compare these");

    expect(
      await screen.findByText("One of your folders can't be used"),
    ).toBeDefined();
    expect(screen.getAllByText("app: You can't write to it.")).not.toEqual([]);
    await pick(user, "photos");
    await user.click(screen.getByRole("button", { name: /^submit$/i }));
    await screen.findByText("On it.");
    expect(chatFolders).toEqual(["photos", "docs", "notes"]);
  });

  test("a start refused for an added folder says why, also when the folders can't be listed again", async () => {
    const user = await startWith("app", "docs");
    readOnly = ["docs"];
    server.use(
      http.post(`${EXECUTORS}/machine-1/directories`, () =>
        HttpResponse.json({ detail: "No answer" }, { status: 503 }),
      ),
    );

    await send(user, "Compare these");

    expect(
      await screen.findByText("One of your folders can't be used"),
    ).toBeDefined();
    expect(screen.getAllByText(/docs: You can't write to it\./)).not.toEqual(
      [],
    );
    expect(removeButton("docs")).toBeNull();
    await waitFor(() => expect(folderDialog()).not.toBeNull());
  });

  test.each(["an added folder", "the computer"])(
    "a start refused for %s leaves alone what they chose meanwhile",
    async (cause) => {
      const user = await startWith("app", "docs");
      let refuse = () => {};
      const refused = new Promise<void>((resolve) => (refuse = resolve));
      const detail =
        cause === "the computer"
          ? "The Local PC executor reconnected"
          : { message: "Gone.", refused_directory_ref: "docs" };
      server.use(
        http.post(CHATS, async () => {
          await refused;
          return HttpResponse.json({ detail }, { status: 409 });
        }),
        http.post(`${EXECUTORS}/machine-1/directories`, () =>
          HttpResponse.json({ detail: "No answer" }, { status: 503 }),
        ),
      );
      await send(user, "Compare these");

      const chosen = { kind: "cloud" as const };
      act(() => useCopilotUIStore.setState({ newChatExecutionTarget: chosen }));
      refuse();

      await screen.findByText(/can't be used|connection changed/);
      const state = useCopilotUIStore.getState();
      expect(state.newChatExecutionTarget).toBe(chosen);
      expect(state.executionTargetError).toBeNull();
      expect(state.isExecutionTargetPickerOpen).toBe(false);
    },
  );

  test("a computer that changed when the chat starts sends them back to pick, message kept", async () => {
    const user = await startWith("app", "docs");
    server.use(
      http.post(CHATS, () =>
        HttpResponse.json(
          { detail: "The Local PC executor reconnected" },
          { status: 409 },
        ),
      ),
    );

    await send(user, "Compare these");

    await waitFor(() => expect(folderDialog()).not.toBeNull());
    expect(removeButton("docs")).toBeNull();
    expect(screen.getByLabelText(/chat message input/i)).toHaveProperty(
      "value",
      "Compare these",
    );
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

/** The chat, with the details of its computer open. */
async function openTheChat(state = "connected") {
  const user = userEvent.setup();
  renderChat(`?sessionId=${TEST_SESSION_ID}`);
  render(<Toaster />);
  await screen.findByRole("button", {
    name: new RegExp(`Local PC ${state}.*Open Local PC details`),
  });
  await openTheDetails(user);
  return user;
}

async function openTheDetails(user: User) {
  const details = await screen.findByRole("button", {
    name: /Open Local PC details$/,
  });
  if (details.getAttribute("aria-expanded") !== "true") {
    await user.click(details);
  }
  await waitFor(() =>
    expect(details.getAttribute("aria-expanded")).toBe("true"),
  );
}

/** The names in the chat's list of folders; none while it has only one. */
function foldersShown() {
  const heading = screen.queryByText(/^Folders \(the first is/);
  if (!heading) return [];
  return within(heading.parentElement!)
    .getAllByText(/^\/home\/ada\//)
    .map((path) => path.textContent!.replace("/home/ada/", ""));
}

function addButton() {
  return screen.queryByRole("button", { name: "Add a folder" });
}

function removeButton(name: string) {
  return screen.queryByRole("button", {
    name: `Remove folder ${pathOf(name)}`,
  });
}

function folderDialog() {
  return screen.queryByRole("dialog", { name: /^Choose a Folder on/ });
}

async function pick(user: User, name: string) {
  const dialog = await screen.findByRole("dialog", {
    name: "Choose a Folder on Workstation",
  });
  await user.click(await within(dialog).findByRole("button", { name }));
  const use = within(dialog).getByRole("button", { name: "Use This Folder" });
  await waitFor(() => expect(use).toHaveProperty("disabled", false));
  await user.click(use);
  await waitFor(() => expect(folderDialog()).toBeNull());
}

async function addAFolder(user: User, name: string) {
  await user.click(addButton()!);
  await pick(user, name);
}

/** A new chat on the computer, with these folders picked. */
async function startWith(first: string, ...others: string[]) {
  const user = userEvent.setup();
  renderChat("");
  render(<Toaster />);
  await user.click(
    await screen.findByRole("button", { name: "Run on: Cloud" }),
  );
  await user.click(
    await screen.findByRole("menuitemradio", { name: "Workstation, Linux" }),
  );
  await pick(user, first);
  for (const name of others) {
    await user.click(
      await screen.findByRole("button", { name: "Add a folder" }),
    );
    await pick(user, name);
  }
  return user;
}

async function send(user: User, message: string) {
  const input = screen.getByLabelText(/chat message input/i);
  await waitFor(() => expect(input).toHaveProperty("disabled", false));
  await user.type(input, message);
  await user.click(screen.getByRole("button", { name: /^submit$/i }));
}
