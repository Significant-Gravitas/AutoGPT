import { useCopilotUIStore } from "@/app/(platform)/copilot/store";
import type { DirectoryCreateRequest } from "@/app/api/__generated__/models/directoryCreateRequest";
import type { DirectoryListRequest } from "@/app/api/__generated__/models/directoryListRequest";
import type { ExecutorMachine } from "@/app/api/__generated__/models/executorMachine";
import { server } from "@/mocks/mock-server";
import { Key, storage } from "@/services/storage/local-storage";
import {
  act,
  fireEvent,
  render,
  screen,
  waitFor,
} from "@/tests/integrations/test-utils";
import { expectTypingKept } from "@/tests/integrations/typing";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { ExecutionTargetPicker } from "../ExecutionTargetPicker";

const EXECUTORS_URL = "http://localhost:3000/api/proxy/api/copilot/executors";

vi.mock("@/lib/auth/hooks/useAuth", () => ({
  useAuth: () => ({ user: { id: "user-1" } }),
}));

// A Mac whose app can make folders, and one from before it could.
const MAC: ExecutorMachine = {
  machine_id: "machine-mac",
  connection_id: "connection-1",
  display_name: "Laptop",
  platform: "darwin",
  arch: "arm64",
  shim_version: "0.13.0",
  capabilities: ["directory_browse", "directory_create"],
};
const OLDER_MAC: ExecutorMachine = {
  ...MAC,
  shim_version: "0.12.2",
  capabilities: ["directory_browse"],
};

interface Folder {
  name: string;
  path: string;
  children: Folder[];
}

// What the computer answers a try to make a folder with, in place of making
// it: its own code and sentence, or a bare status.
interface Refusal {
  status: number;
  code?: string;
  sentence?: string;
  // Whether the platform says the sentence is the computer's, written for
  // the person. It says so for a name the computer won't take, one that is
  // taken, a place it can't write to and too many folders.
  showMessage?: boolean;
  // What the computer gives as its reason, with a folder that didn't answer.
  reason?: string;
  // The folder is made all the same, as by a share that answers too late.
  madeAnyway?: boolean;
}

function aHome(): Folder {
  return {
    name: "ada",
    path: "/Users/ada",
    children: [
      { name: "Documents", path: "/Users/ada/Documents", children: [] },
      { name: "Projects", path: "/Users/ada/Projects", children: [] },
    ],
  };
}

function refOf(folder: Folder) {
  return `ref:${folder.path}`;
}

function find(folder: Folder, ref: string): Folder | null {
  if (refOf(folder) === ref) return folder;
  for (const child of folder.children) {
    const inside = find(child, ref);
    if (inside) return inside;
  }
  return null;
}

function entry(folder: Folder) {
  return {
    directory_ref: refOf(folder),
    name: folder.name,
    path: folder.path,
    hidden: false,
  };
}

// Connects one computer whose home folder the chooser opens in. It makes the
// folders it is asked for, unless `refusals` holds an answer for the next
// try. Returns what it was asked to make, and to list.
function connect(machine: ExecutorMachine, refusals: Refusal[] = []) {
  const home = aHome();
  const asked: DirectoryCreateRequest[] = [];
  const listed: string[] = [];
  const held: Array<() => void> = [];
  const computer = {
    asked,
    listed,
    held,
    holdTheNext: false,
    // A folder, by its path, whose listing fails.
    cannotList: "",
    // The next listings of a folder are each answered once the next of
    // these is done.
    listingsHeld: [] as Array<Promise<void>>,
  };
  server.use(
    http.get(EXECUTORS_URL, () => HttpResponse.json({ executors: [machine] })),
    http.post(
      `${EXECUTORS_URL}/${machine.machine_id}/directories`,
      async ({ request }) => {
        const body = (await request.json()) as DirectoryListRequest;
        const listing = {
          connection_id: machine.connection_id,
          browse_id: "browse-1",
          next_cursor: null,
          truncated: false,
          expires_at: 1,
        };
        if (!body.directory_ref) {
          listed.push("Computer");
          return HttpResponse.json({
            ...listing,
            current: null,
            parent_ref: null,
            entries: [entry(home)],
            home_ref: refOf(home),
          });
        }
        const folder = find(home, body.directory_ref);
        if (!folder) {
          return HttpResponse.json({ detail: "gone" }, { status: 409 });
        }
        listed.push(folder.path);
        await computer.listingsHeld.shift();
        if (folder.path === computer.cannotList) {
          return HttpResponse.json({ detail: "busy" }, { status: 502 });
        }
        return HttpResponse.json({
          ...listing,
          current: entry(folder),
          parent_ref: null,
          entries: folder.children.map(entry),
        });
      },
    ),
    http.post(
      `${EXECUTORS_URL}/${machine.machine_id}/directories/create`,
      async ({ request }) => {
        const body = (await request.json()) as DirectoryCreateRequest;
        asked.push(body);
        if (computer.holdTheNext) {
          computer.holdTheNext = false;
          await new Promise<void>((resolve) => held.push(resolve));
        }
        const refusal = refusals.shift();
        const parent = find(home, body.directory_ref);
        const made = {
          name: body.name.trim(),
          path: `${parent?.path}/${body.name.trim()}`,
          children: [],
        };
        if (refusal) {
          if (refusal.madeAnyway) parent?.children.push(made);
          const detail = refusal.code
            ? {
                code: refusal.code,
                message: refusal.sentence,
                details: refusal.reason ? { reason: refusal.reason } : {},
                show_message: refusal.showMessage ?? false,
              }
            : "The Local PC executor reconnected";
          return HttpResponse.json({ detail }, { status: refusal.status });
        }
        if (!parent) {
          return HttpResponse.json({ detail: "gone" }, { status: 409 });
        }
        parent.children.push(made);
        return HttpResponse.json({
          connection_id: machine.connection_id,
          browse_id: body.browse_id,
          created: entry(made),
        });
      },
    ),
  );
  return computer;
}

type User = ReturnType<typeof userEvent.setup>;

async function openTheChooser(user: User, machine: ExecutorMachine) {
  await user.click(screen.getByRole("button", { name: "Run on: Cloud" }));
  await user.click(
    await screen.findByRole("menuitemradio", {
      name: `${machine.display_name}, macOS`,
    }),
  );
  await screen.findByRole("dialog", {
    name: `Choose a Folder on ${machine.display_name}`,
  });
  await screen.findByText("/Users/ada");
}

function newFolder() {
  return screen.getByRole("button", { name: "New Folder" });
}

function nameBox() {
  return screen.getByRole<HTMLInputElement>("textbox", {
    name: "Name of the new folder",
  });
}

function folderNames() {
  const list = screen.queryByRole("list", { name: "Folders" });
  if (!list) return [];
  return Array.from(list.querySelectorAll("li > button")).map(
    (button) => button.textContent,
  );
}

function path() {
  return Array.from(
    screen
      .getByRole("navigation", { name: "Folder path" })
      .querySelectorAll("button"),
  ).map((button) => button.textContent);
}

// The controls of the chooser's bottom bar, in the order a person meets them.
function bottomBar() {
  const bar = screen.getByTestId("modal-footer");
  return Array.from(bar.querySelectorAll("button")).map((control) =>
    control.getAttribute("role") === "switch"
      ? `switch: ${bar.querySelector(`label[for="${control.id}"]`)?.textContent}`
      : control.textContent,
  );
}

// A request made after a held answer was let go, and answered, is how these
// tests know the held answer has arrived too.
async function theLateAnswerHasArrived() {
  await fetch(EXECUTORS_URL);
  await act(async () => {
    await new Promise((resolve) => setTimeout(resolve, 0));
  });
}

async function startNaming(user: User) {
  await user.click(newFolder());
  return nameBox();
}

function resetTargetStore() {
  useCopilotUIStore.setState({
    newChatExecutionTarget: { kind: "cloud" },
    isExecutionTargetPickerOpen: false,
    executionTargetError: null,
  });
}

beforeEach(() => {
  resetTargetStore();
  storage.set(Key.COPILOT_LOCAL_PC_WARNING_ACKED, "user-1");
});

afterEach(() => {
  storage.clean(Key.COPILOT_LOCAL_PC_WARNING_ACKED);
  resetTargetStore();
  vi.restoreAllMocks();
});

describe("New Folder in the folder chooser", () => {
  it("sits first in the bottom bar, and is off at Computer", async () => {
    const user = userEvent.setup();
    connect(MAC);

    render(<ExecutionTargetPicker />);
    await openTheChooser(user, MAC);

    expect(bottomBar()).toEqual([
      "New Folder",
      "switch: Show hidden folders",
      "Cancel",
      "Use This Folder",
    ]);
    expect(newFolder()).toHaveProperty("disabled", false);

    await user.click(screen.getByRole("button", { name: "Computer roots" }));

    // A folder is made in a folder: Computer is a list of them, and no place.
    await waitFor(() => expect(path()).toEqual(["Computer"]));
    expect(newFolder()).toHaveProperty("disabled", true);
  });

  it("names the folder in a row at the top, with a name ready to type over", async () => {
    const user = userEvent.setup();
    const computer = connect(MAC);

    render(<ExecutionTargetPicker />);
    await openTheChooser(user, MAC);
    const box = await startNaming(user);

    expect(box.value).toBe("New Folder");
    expect(document.activeElement).toBe(box);
    expect([box.selectionStart, box.selectionEnd]).toEqual([0, 10]);
    // One name at a time, and the folders stay on show under the row.
    expect(newFolder()).toHaveProperty("disabled", true);
    expect(folderNames()).toEqual(["Documents", "Projects"]);
    expect(computer.asked).toEqual([]);
  });

  it("makes the folder on Enter, by the open folder's reference and the name alone, and opens it", async () => {
    const user = userEvent.setup();
    const computer = connect(MAC);

    render(<ExecutionTargetPicker />);
    await openTheChooser(user, MAC);
    await startNaming(user);
    await user.keyboard("Reports{Enter}");

    expect(await screen.findByText("/Users/ada/Reports")).toBeDefined();
    expect(computer.asked).toEqual([
      {
        expected_connection_id: "connection-1",
        browse_id: "browse-1",
        directory_ref: "ref:/Users/ada",
        name: "Reports",
      },
    ]);
    expect(path()).toEqual(["Computer", "ada", "Reports"]);
    expect(computer.listed.at(-1)).toBe("/Users/ada/Reports");
    expect(screen.queryByRole("textbox")).toBeNull();
    expect(screen.getByText("This folder has no subfolders.")).toBeDefined();
    // The new folder is the one "Use This Folder" would use.
    expect(
      screen.getByRole("button", { name: "Use This Folder" }),
    ).toHaveProperty("disabled", false);
    await waitFor(() => expect(document.activeElement).toBe(newFolder()));
  });

  it("makes it with the Create button too, under the name it opened with", async () => {
    const user = userEvent.setup();
    const computer = connect(MAC);

    render(<ExecutionTargetPicker />);
    await openTheChooser(user, MAC);
    await startNaming(user);
    await user.click(screen.getByRole("button", { name: "Create" }));

    expect(await screen.findByText("/Users/ada/New Folder")).toBeDefined();
    expect(computer.asked.map((ask) => ask.name)).toEqual(["New Folder"]);
  });

  it("uses the new folder for the chat", async () => {
    const user = userEvent.setup();
    connect(MAC);

    render(<ExecutionTargetPicker />);
    await openTheChooser(user, MAC);
    await startNaming(user);
    await user.keyboard("Reports{Enter}");
    await screen.findByText("/Users/ada/Reports");
    await user.click(screen.getByRole("button", { name: "Use This Folder" }));

    expect(useCopilotUIStore.getState().newChatExecutionTarget).toMatchObject({
      kind: "local",
      machineID: "machine-mac",
      browseID: "browse-1",
      directoryRef: "ref:/Users/ada/Reports",
      displayPath: "/Users/ada/Reports",
    });
  });

  it.each([
    [422, "DIRECTORY_NAME_INVALID", "A folder name can't contain / or \\."],
    [422, "DIRECTORY_NAME_INVALID", "A folder name can't begin with a dot."],
    [409, "DIRECTORY_EXISTS", "A folder named “Documents” is already here."],
    [
      409,
      "DIRECTORY_CREATE_LIMIT",
      "Too many folders were made from this window. Close it and open it again to make more.",
    ],
    [409, "DIRECTORY_UNAVAILABLE", "This account can't make folders here."],
  ])(
    "shows the computer's own sentence for a folder it did not make (%i %s)",
    async (status, code, sentence) => {
      const user = userEvent.setup();
      const computer = connect(MAC, [
        { status, code, sentence, showMessage: true },
      ]);

      render(<ExecutionTargetPicker />);
      await openTheChooser(user, MAC);
      const box = await startNaming(user);
      await user.keyboard("Documents{Enter}");

      const said = await screen.findByRole("alert");
      expect(said.textContent).toBe(sentence);
      // The name stays for another try, and is the box the sentence is about.
      expect(nameBox()).toBe(box);
      expect(box.value).toBe("Documents");
      expect(box.getAttribute("aria-invalid")).toBe("true");
      expect(box.getAttribute("aria-describedby")).toBe(said.id);
      expect(path()).toEqual(["Computer", "ada"]);

      await user.clear(box);
      await user.keyboard("Reports{Enter}");

      expect(await screen.findByText("/Users/ada/Reports")).toBeDefined();
      expect(computer.asked.map((ask) => ask.name)).toEqual([
        "Documents",
        "Reports",
      ]);
    },
  );

  it("says so in its own words when the computer gave no answer of its own", async () => {
    const user = userEvent.setup();
    connect(MAC, [
      { status: 502, code: "MACHINE_REQUEST_TIMEOUT", sentence: "no answer" },
    ]);

    render(<ExecutionTargetPicker />);
    await openTheChooser(user, MAC);
    await startNaming(user);
    await user.keyboard("Reports{Enter}");

    expect((await screen.findByRole("alert")).textContent).toBe(
      "Could not make the folder. Try again.",
    );
    expect(nameBox().value).toBe("Reports");
  });

  it("puts the list and the focus back on Cancel, and asks nothing of the computer", async () => {
    const user = userEvent.setup();
    const computer = connect(MAC);

    render(<ExecutionTargetPicker />);
    await openTheChooser(user, MAC);
    await startNaming(user);
    await user.keyboard("Reports");
    await user.click(screen.getByRole("button", { name: "Cancel new folder" }));

    expect(screen.queryByRole("textbox")).toBeNull();
    await waitFor(() => expect(document.activeElement).toBe(newFolder()));
    expect(newFolder()).toHaveProperty("disabled", false);
    expect(computer.asked).toEqual([]);
    // The chooser itself is still open, on the folder it was on.
    expect(path()).toEqual(["Computer", "ada"]);

    // And the next name starts afresh.
    expect((await startNaming(user)).value).toBe("New Folder");
  });

  it("asks once however long Enter is held or Create is pressed again", async () => {
    const user = userEvent.setup();
    const computer = connect(MAC);
    computer.holdTheNext = true;

    render(<ExecutionTargetPicker />);
    await openTheChooser(user, MAC);
    await startNaming(user);
    await user.keyboard("Reports{Enter>3/}");
    await waitFor(() => expect(computer.asked).toHaveLength(1));
    await user.keyboard("{Enter}");
    expect(
      screen.getByRole("button", { name: "Cancel new folder" }),
    ).toHaveProperty("disabled", true);

    computer.held.splice(0).forEach((answer) => answer());

    expect(await screen.findByText("/Users/ada/Reports")).toBeDefined();
    expect(computer.asked).toHaveLength(1);
  });

  it("does not ask again for a name the computer refused while Enter is still held", async () => {
    const user = userEvent.setup();
    const computer = connect(MAC, [
      {
        status: 409,
        code: "DIRECTORY_EXISTS",
        sentence: "A folder named “Documents” is already here.",
        showMessage: true,
      },
    ]);

    render(<ExecutionTargetPicker />);
    await openTheChooser(user, MAC);
    await startNaming(user);
    await user.keyboard("Documents{Enter}");
    await screen.findByRole("alert");
    // The key repeats for as long as it is down, which the browser marks.
    fireEvent.keyDown(nameBox(), { key: "Enter", code: "Enter", repeat: true });

    // Asking would switch the row's Cancel off at once, before any answer.
    expect(
      screen.getByRole("button", { name: "Cancel new folder" }),
    ).toHaveProperty("disabled", false);
    expect(computer.asked).toHaveLength(1);
    expect(nameBox().value).toBe("Documents");
  });

  it("is off while a folder that did not load is on show", async () => {
    const user = userEvent.setup();
    const computer = connect(MAC);
    computer.cannotList = "/Users/ada/Projects";

    render(<ExecutionTargetPicker />);
    await openTheChooser(user, MAC);
    await user.click(screen.getByRole("button", { name: "Projects" }));

    // The folder on show is none: a folder made now would land in the one
    // before it, which the person has left.
    await screen.findByText(
      "Could not load folders from this computer. Try again.",
    );
    expect(newFolder()).toHaveProperty("disabled", true);
    await user.click(newFolder());
    expect(screen.queryByRole("textbox")).toBeNull();
    expect(computer.asked).toEqual([]);
  });

  it("lets go of the name when another folder is opened", async () => {
    const user = userEvent.setup();
    const computer = connect(MAC);

    render(<ExecutionTargetPicker />);
    await openTheChooser(user, MAC);
    await startNaming(user);
    await user.keyboard("Reports");
    await user.click(screen.getByRole("button", { name: "Projects" }));

    expect(await screen.findByText("/Users/ada/Projects")).toBeDefined();
    expect(screen.queryByRole("textbox")).toBeNull();
    expect(newFolder()).toHaveProperty("disabled", false);
    expect(computer.asked).toEqual([]);
  });

  it("shows exactly what is typed into the name", async () => {
    const user = userEvent.setup();
    connect(MAC);

    render(<ExecutionTargetPicker />);
    await openTheChooser(user, MAC);
    const box = await startNaming(user);
    await user.clear(box);

    await expectTypingKept(box, "報告 2026");
    await expectTypingKept(box, "Q3 ", 0);
  });

  it("shows a sentence because the platform says it is the computer's, whatever its code", async () => {
    const user = userEvent.setup();
    connect(MAC, [
      {
        status: 409,
        code: "DIRECTORY_SOMETHING_NEWER",
        sentence: "A sentence from a newer computer.",
        showMessage: true,
      },
    ]);

    render(<ExecutionTargetPicker />);
    await openTheChooser(user, MAC);
    await startNaming(user);
    await user.keyboard("Reports{Enter}");

    expect((await screen.findByRole("alert")).textContent).toBe(
      "A sentence from a newer computer.",
    );
  });

  it.each([
    // The real shape of a reference that is over on the computer.
    [
      "DIRECTORY_REFERENCE_INVALID",
      "The directory reference is invalid or expired",
    ],
    // One of the codes that usually carries a sentence, without the say-so.
    ["DIRECTORY_EXISTS", "Not a sentence for a person."],
  ])(
    "starts over, and shows nothing of the message, for a 409 %s the platform does not call a sentence",
    async (code, sentence) => {
      const user = userEvent.setup();
      connect(MAC, [{ status: 409, code, sentence, showMessage: false }]);

      render(<ExecutionTargetPicker />);
      await openTheChooser(user, MAC);
      await startNaming(user);
      await user.keyboard("Reports{Enter}");

      await screen.findAllByText(/computer or folder changed/i);
      expect(screen.queryByText(sentence)).toBeNull();
      expect(screen.queryByRole("textbox")).toBeNull();
      expect(screen.getByRole("button", { name: "Retry" })).toBeDefined();
      expect(newFolder()).toHaveProperty("disabled", true);
    },
  );

  it("starts over when the computer took too long, and says the folder may have been made", async () => {
    const user = userEvent.setup();
    const computer = connect(MAC, [
      {
        status: 409,
        code: "DIRECTORY_UNAVAILABLE",
        sentence: "The folder didn't answer in time; try again later.",
        reason: "not_answering",
        madeAnyway: true,
      },
    ]);

    render(<ExecutionTargetPicker />);
    await openTheChooser(user, MAC);
    await startNaming(user);
    await user.keyboard("Reports{Enter}");

    expect(
      await screen.findByText(
        "Laptop took too long to answer. The folder may have been made anyway, so look for it before trying again.",
      ),
    ).toBeDefined();
    // The computer has let go of every reference by then, so the chooser
    // asks for its folders afresh, and the list shows what is there now.
    await waitFor(() =>
      expect(folderNames()).toEqual(["Documents", "Projects", "Reports"]),
    );
    expect(computer.listed).toEqual([
      "Computer",
      "/Users/ada",
      "Computer",
      "/Users/ada",
    ]);
    expect(computer.asked).toHaveLength(1);
    expect(screen.queryByRole("textbox")).toBeNull();
    expect(screen.queryByText(/didn't answer in time/)).toBeNull();
    expect(screen.queryByRole("button", { name: "Retry" })).toBeNull();
    await waitFor(() => expect(document.activeElement).toBe(newFolder()));

    // The sentence goes once the person goes anywhere.
    await user.click(screen.getByRole("button", { name: "Projects" }));
    await screen.findByText("/Users/ada/Projects");
    expect(screen.queryByText(/took too long to answer/)).toBeNull();
  });

  it("does not keep that sentence for the next time the chooser opens", async () => {
    const user = userEvent.setup();
    connect(MAC, [
      {
        status: 409,
        code: "DIRECTORY_UNAVAILABLE",
        sentence: "The folder didn't answer in time; try again later.",
        reason: "not_answering",
      },
    ]);

    render(<ExecutionTargetPicker />);
    await openTheChooser(user, MAC);
    await startNaming(user);
    await user.keyboard("Reports{Enter}");
    await screen.findByText(/took too long to answer/);
    await waitFor(() =>
      expect(folderNames()).toEqual(["Documents", "Projects"]),
    );
    await user.click(screen.getByRole("button", { name: "Cancel" }));
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    await user.click(screen.getByRole("button", { name: "Choose folder" }));

    await screen.findByText("/Users/ada");
    expect(screen.queryByText(/took too long to answer/)).toBeNull();
  });

  it.each([
    ["is made", []],
    // An answer that would start the chooser over, had the person stayed.
    [
      "turns out to have been asked of a chooser that was over,",
      [
        {
          status: 409,
          code: "DIRECTORY_REFERENCE_INVALID",
          sentence: "The directory reference is invalid or expired",
        },
      ],
    ],
    [
      "was asked of a computer that took too long,",
      [
        {
          status: 409,
          code: "DIRECTORY_UNAVAILABLE",
          sentence: "The folder didn't answer in time; try again later.",
          reason: "not_answering",
        },
      ],
    ],
  ])(
    "stays where the person has gone when the folder %s after they left",
    async (_how, refusals) => {
      const user = userEvent.setup();
      const computer = connect(MAC, refusals);
      computer.holdTheNext = true;

      render(<ExecutionTargetPicker />);
      await openTheChooser(user, MAC);
      await startNaming(user);
      await user.keyboard("Reports{Enter}");
      await waitFor(() => expect(computer.asked).toHaveLength(1));
      // The answer is slow, and the person opens another folder meanwhile.
      await user.click(screen.getByRole("button", { name: "Projects" }));
      await screen.findByText("/Users/ada/Projects");

      computer.held.splice(0).forEach((answer) => answer());
      await theLateAnswerHasArrived();

      expect(screen.getByText("/Users/ada/Projects")).toBeDefined();
      expect(path()).toEqual(["Computer", "ada", "Projects"]);
      expect(computer.listed.at(-1)).toBe("/Users/ada/Projects");
      expect(screen.queryByRole("alert")).toBeNull();
      expect(screen.queryByText(/computer or folder changed/i)).toBeNull();
      expect(screen.queryByText(/took too long to answer/)).toBeNull();
      expect(screen.queryByRole("textbox")).toBeNull();
      expect(newFolder()).toHaveProperty("disabled", false);
    },
  );

  it("leaves the focus where the person put it while the new folder was opening", async () => {
    const user = userEvent.setup();
    const computer = connect(MAC);
    let answer = () => {};

    render(<ExecutionTargetPicker />);
    await openTheChooser(user, MAC);
    await startNaming(user);
    computer.listingsHeld.push(
      new Promise<void>((resolve) => {
        answer = resolve;
      }),
    );
    await user.keyboard("Reports{Enter}");
    await screen.findByText("Loading folders…");
    const computerInThePath = screen.getByRole("button", {
      name: "Computer roots",
    });
    computerInThePath.focus();

    answer();
    await screen.findByText("/Users/ada/Reports");
    await waitFor(() => expect(newFolder()).toHaveProperty("disabled", false));
    await theLateAnswerHasArrived();

    expect(document.activeElement).toBe(computerInThePath);
  });

  it("is off while a folder's listing is on its way", async () => {
    const user = userEvent.setup();
    const computer = connect(MAC);
    let answer = () => {};

    render(<ExecutionTargetPicker />);
    await openTheChooser(user, MAC);
    computer.listingsHeld.push(
      new Promise<void>((resolve) => {
        answer = resolve;
      }),
    );
    await user.click(screen.getByRole("button", { name: "Projects" }));

    await screen.findByText("Loading folders…");
    expect(newFolder()).toHaveProperty("disabled", true);

    answer();
    await screen.findByText("/Users/ada/Projects");
    expect(newFolder()).toHaveProperty("disabled", false);
  });

  it("starts the chooser over when the computer reconnected meanwhile", async () => {
    const user = userEvent.setup();
    connect(MAC, [{ status: 409 }]);

    render(<ExecutionTargetPicker />);
    await openTheChooser(user, MAC);
    await startNaming(user);
    await user.keyboard("Reports{Enter}");

    await screen.findAllByText(/computer or folder changed/i);
    expect(screen.queryByRole("textbox")).toBeNull();
    expect(screen.getByRole("button", { name: "Retry" })).toBeDefined();
    expect(newFolder()).toHaveProperty("disabled", true);
  });
});

describe("New Folder on a computer whose AutoGPT is too old to make folders", () => {
  it("says the app needs an update, and asks the computer for nothing", async () => {
    const user = userEvent.setup();
    const computer = connect(OLDER_MAC);

    render(<ExecutionTargetPicker />);
    await openTheChooser(user, OLDER_MAC);

    // The button is there all the same: pressing it is how a person learns why.
    expect(bottomBar()[0]).toBe("New Folder");
    expect(screen.queryByText(/needs an update/)).toBeNull();
    await user.click(newFolder());

    expect(
      screen.getByText(
        "AutoGPT on Laptop needs an update before it can make folders from here. Until then, make the folder on that computer and it will show in this list.",
      ),
    ).toBeDefined();
    expect(screen.queryByRole("textbox")).toBeNull();
    expect(computer.asked).toEqual([]);
    // Choosing a folder goes on as before.
    expect(folderNames()).toEqual(["Documents", "Projects"]);
    expect(
      screen.getByRole("button", { name: "Use This Folder" }),
    ).toHaveProperty("disabled", false);
  });

  it("says the same when the platform finds the app too old after all", async () => {
    const user = userEvent.setup();
    connect(MAC, [
      {
        status: 409,
        code: "DIRECTORY_CREATE_UNSUPPORTED",
        sentence:
          "AutoGPT on this computer needs an update before it can make folders from here.",
      },
    ]);

    render(<ExecutionTargetPicker />);
    await openTheChooser(user, MAC);
    await startNaming(user);
    await user.keyboard("Reports{Enter}");

    expect(
      await screen.findByText(/AutoGPT on Laptop needs an update/),
    ).toBeDefined();
    expect(screen.queryByRole("textbox")).toBeNull();
    expect(path()).toEqual(["Computer", "ada"]);
  });
});
