import { useCopilotUIStore } from "@/app/(platform)/copilot/store";
import type { DirectoryListRequest } from "@/app/api/__generated__/models/directoryListRequest";
import type { ExecutorMachine } from "@/app/api/__generated__/models/executorMachine";
import { server } from "@/mocks/mock-server";
import { Key, storage } from "@/services/storage/local-storage";
import { act, render, screen, waitFor } from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { LocalFolderPicker } from "../components/LocalFolderPicker/LocalFolderPicker";
import { ExecutionTargetPicker } from "../ExecutionTargetPicker";

const EXECUTORS_URL = "http://localhost:3000/api/proxy/api/copilot/executors";

vi.mock("@/lib/auth/hooks/useAuth", () => ({
  useAuth: () => ({ user: { id: "user-1" } }),
}));

const MAC: ExecutorMachine = {
  machine_id: "machine-mac",
  connection_id: "connection-1",
  display_name: "Laptop",
  platform: "darwin",
  arch: "arm64",
  shim_version: "0.12.2",
  capabilities: ["files", "shell"],
};
const WINDOWS: ExecutorMachine = {
  ...MAC,
  machine_id: "machine-windows",
  display_name: "Workstation",
  platform: "windows",
  arch: "x86_64",
};
const LINUX: ExecutorMachine = {
  ...MAC,
  machine_id: "machine-linux",
  display_name: "Server",
  platform: "linux",
  arch: "x86_64",
};

interface Folder {
  name: string;
  path: string;
  hidden?: boolean;
  children?: Folder[];
}

// What the computer's app says with a listing. "everything": which folders
// its file manager hides, and which top-level entry is the home folder.
// "neither": as an app from before it said either, which is what computers
// run until they update.
type Says = "everything" | "neither";

interface Computer {
  machine: ExecutorMachine;
  says: Says;
  roots: Folder[];
  // Null where the home folder is not at the top level.
  home?: Folder | null;
  // Answers in place of a listing, for the folders named by path.
  failing?: Record<string, number>;
  // Folders listed a page at a time, by path: how many on each page.
  pageSize?: Record<string, number>;
  // Folders, by path, whose next listings are each answered only once the
  // next of these is done. Listings after those are answered at once.
  held?: Record<string, Array<Promise<void>>>;
}

function refOf(folder: Folder) {
  return `ref:${folder.path}`;
}

function find(folders: Folder[], ref: string): Folder | null {
  for (const folder of folders) {
    if (refOf(folder) === ref) return folder;
    const inside = find(folder.children ?? [], ref);
    if (inside) return inside;
  }
  return null;
}

function parentOf(folders: Folder[], ref: string): Folder | null {
  for (const folder of folders) {
    const children = folder.children ?? [];
    if (children.some((child) => refOf(child) === ref)) return folder;
    const inside = parentOf(children, ref);
    if (inside) return inside;
  }
  return null;
}

function entry(folder: Folder, says: Says, listed: boolean) {
  const named = {
    directory_ref: refOf(folder),
    name: folder.name,
    path: folder.path,
  };
  if (says === "neither") return named;
  return { ...named, hidden: listed ? !!folder.hidden : false };
}

// Connects one computer and answers its folder listings as its app would.
// Returns the listing requests it was sent, as the folder each one named.
function connect(computer: Computer) {
  const asked: string[] = [];
  const { machine, says, roots } = computer;
  const home = computer.home === undefined ? roots[0] : computer.home;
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
          asked.push("Computer");
          const status = computer.failing?.Computer;
          if (status) return HttpResponse.json({ detail: "no" }, { status });
          return HttpResponse.json({
            ...listing,
            current: null,
            parent_ref: null,
            entries: roots.map((root) => entry(root, says, false)),
            ...(says === "everything"
              ? { home_ref: home ? refOf(home) : null }
              : {}),
          });
        }
        const folder = find(roots, body.directory_ref);
        if (!folder) {
          return HttpResponse.json({ detail: "gone" }, { status: 409 });
        }
        asked.push(body.cursor ? `${folder.path} (more)` : folder.path);
        await computer.held?.[folder.path]?.shift();
        const status = computer.failing?.[folder.path];
        if (status) return HttpResponse.json({ detail: "no" }, { status });
        const parent = parentOf(roots, body.directory_ref);
        const children = folder.children ?? [];
        const size = computer.pageSize?.[folder.path] ?? children.length;
        const from = body.cursor ? Number(body.cursor) : 0;
        return HttpResponse.json({
          ...listing,
          current: entry(folder, says, false),
          parent_ref: parent ? refOf(parent) : null,
          entries: children
            .slice(from, from + size)
            .map((child) => entry(child, says, true)),
          next_cursor:
            from + size < children.length ? String(from + size) : null,
        });
      },
    ),
  );
  return asked;
}

const MAC_HOME: Folder = {
  name: "ada",
  path: "/Users/ada",
  children: [
    { name: ".config", path: "/Users/ada/.config", hidden: true },
    { name: ".ssh", path: "/Users/ada/.ssh", hidden: true },
    { name: "Documents", path: "/Users/ada/Documents" },
    // No dot in its name: macOS hides it with a flag only the computer reads.
    { name: "Library", path: "/Users/ada/Library", hidden: true },
    {
      name: "Projects",
      path: "/Users/ada/Projects",
      children: [
        { name: ".git", path: "/Users/ada/Projects/.git", hidden: true },
      ],
    },
  ],
};
const MAC_DISK: Folder = { name: "Backup", path: "/Volumes/Backup" };

const WINDOWS_HOME: Folder = {
  name: "ada",
  path: "C:\\Users\\ada",
  children: [
    // Explorer shows a name that begins with a dot like any other.
    { name: ".vscode", path: "C:\\Users\\ada\\.vscode" },
    { name: "AppData", path: "C:\\Users\\ada\\AppData", hidden: true },
    { name: "Documents", path: "C:\\Users\\ada\\Documents" },
  ],
};
const WINDOWS_DISK: Folder = { name: "C:\\", path: "C:\\" };

const PLATFORM_LABEL: Record<string, string> = {
  darwin: "macOS",
  windows: "Windows",
  linux: "Linux",
};

type User = ReturnType<typeof userEvent.setup>;

async function openTheChooser(user: User, machine: ExecutorMachine) {
  await user.click(screen.getByRole("button", { name: "Run on: Cloud" }));
  await user.click(
    await screen.findByRole("menuitemradio", {
      name: `${machine.display_name}, ${PLATFORM_LABEL[machine.platform]}`,
    }),
  );
  await screen.findByRole("dialog", {
    name: `Choose a Folder on ${machine.display_name}`,
  });
}

function folderNames() {
  const list = screen.queryByRole("list", { name: "Folders" });
  if (!list) return [];
  return Array.from(list.querySelectorAll("li > button"))
    .map((button) => button.textContent)
    .filter((name) => name !== "Load More Folders");
}

function path() {
  return Array.from(
    screen
      .getByRole("navigation", { name: "Folder path" })
      .querySelectorAll("button"),
  ).map((button) => button.textContent);
}

function showHidden() {
  return screen.getByRole("switch", { name: "Show hidden folders" });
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

describe("where the folder chooser opens", () => {
  it("opens in the home folder the computer names, with Computer one step up", async () => {
    const user = userEvent.setup();
    const asked = connect({
      machine: MAC,
      says: "everything",
      // Not the first entry: the chooser goes by what the computer names.
      roots: [MAC_DISK, MAC_HOME],
      home: MAC_HOME,
    });

    render(<ExecutionTargetPicker />);
    await openTheChooser(user, MAC);

    expect(await screen.findByText("/Users/ada")).toBeDefined();
    expect(path()).toEqual(["Computer", "ada"]);
    expect(folderNames()).toEqual(["Documents", "Projects"]);
    expect(asked).toEqual(["Computer", "/Users/ada"]);
    expect(
      screen.getByRole("button", { name: "Use This Folder" }),
    ).toHaveProperty("disabled", false);

    await user.click(
      screen.getByRole("button", { name: "Go to parent folder" }),
    );

    await waitFor(() => expect(folderNames()).toEqual(["Backup", "ada"]));
    expect(path()).toEqual(["Computer"]);
    expect(screen.queryByText("/Users/ada")).toBeNull();
    // Going up to Computer stays there: it does not open the home folder
    // again.
    expect(asked).toEqual(["Computer", "/Users/ada", "Computer"]);
  });

  it("reaches Computer from the path as well", async () => {
    const user = userEvent.setup();
    connect({
      machine: WINDOWS,
      says: "everything",
      roots: [WINDOWS_HOME, WINDOWS_DISK],
    });

    render(<ExecutionTargetPicker />);
    await openTheChooser(user, WINDOWS);
    await screen.findByText("C:\\Users\\ada");
    await user.click(screen.getByRole("button", { name: "Computer roots" }));

    await waitFor(() => expect(folderNames()).toEqual(["ada", "C:\\"]));
    expect(path()).toEqual(["Computer"]);
  });

  it("opens the first folder of a computer whose app names no home folder yet", async () => {
    const user = userEvent.setup();
    const asked = connect({
      machine: MAC,
      says: "neither",
      roots: [MAC_HOME, MAC_DISK],
    });

    render(<ExecutionTargetPicker />);
    await openTheChooser(user, MAC);

    expect(await screen.findByText("/Users/ada")).toBeDefined();
    expect(path()).toEqual(["Computer", "ada"]);
    expect(asked).toEqual(["Computer", "/Users/ada"]);
  });

  it.each([
    [
      "a Windows drive",
      WINDOWS,
      [WINDOWS_DISK, { name: "D:\\", path: "D:\\" }],
    ],
    ["a macOS volume", MAC, [MAC_DISK]],
    [
      "a Linux removable disk",
      LINUX,
      [{ name: "USB", path: "/run/media/ada/USB" }],
    ],
  ])(
    "starts at Computer when such a computer lists %s first",
    async (_what, machine, roots) => {
      const user = userEvent.setup();
      const asked = connect({ machine, says: "neither", roots });

      render(<ExecutionTargetPicker />);
      await openTheChooser(user, machine);

      await waitFor(() =>
        expect(folderNames()).toEqual(roots.map((root) => root.name)),
      );
      expect(path()).toEqual(["Computer"]);
      expect(asked).toEqual(["Computer"]);
    },
  );

  it("starts at Computer when the computer says its home folder is not there", async () => {
    const user = userEvent.setup();
    const asked = connect({
      machine: LINUX,
      says: "everything",
      // A folder that is no disk: only the computer's word keeps it shut.
      roots: [{ name: "shared", path: "/srv/shared" }],
      home: null,
    });

    render(<ExecutionTargetPicker />);
    await openTheChooser(user, LINUX);

    await waitFor(() => expect(folderNames()).toEqual(["shared"]));
    expect(path()).toEqual(["Computer"]);
    expect(asked).toEqual(["Computer"]);
  });

  it.each([409, 502])(
    "starts at Computer, with nothing wrong on show, when the home folder answers %i",
    async (status) => {
      const user = userEvent.setup();
      const asked = connect({
        machine: MAC,
        says: "everything",
        roots: [MAC_HOME, MAC_DISK],
        failing: { "/Users/ada": status },
      });

      render(<ExecutionTargetPicker />);
      await openTheChooser(user, MAC);

      await waitFor(() => expect(folderNames()).toEqual(["ada", "Backup"]));
      expect(path()).toEqual(["Computer"]);
      expect(asked).toEqual(["Computer", "/Users/ada"]);
      expect(screen.queryByRole("alert")).toBeNull();
      expect(useCopilotUIStore.getState().executionTargetError).toBeNull();
      expect(
        screen.getByRole("button", { name: "Use This Folder" }),
      ).toHaveProperty("disabled", true);
    },
  );

  it("opens the home folder when a first try that failed is tried again", async () => {
    const user = userEvent.setup();
    const computer: Computer = {
      machine: MAC,
      says: "everything",
      roots: [MAC_HOME, MAC_DISK],
      failing: { Computer: 503 },
    };
    const asked = connect(computer);

    render(<ExecutionTargetPicker />);
    await openTheChooser(user, MAC);
    await screen.findByText(
      "Could not load folders from this computer. Try again.",
    );
    computer.failing = {};
    await user.click(screen.getByRole("button", { name: "Retry" }));

    expect(await screen.findByText("/Users/ada")).toBeDefined();
    expect(path()).toEqual(["Computer", "ada"]);
    expect(asked).toEqual(["Computer", "Computer", "/Users/ada"]);
  });
});

// A request made after a held answer was let go, and answered, is how these
// tests know the held answer has arrived too.
async function theLateAnswerHasArrived() {
  await fetch(EXECUTORS_URL);
  await act(async () => {
    await new Promise((resolve) => setTimeout(resolve, 0));
  });
}

describe("a home folder that answers late", () => {
  it("does not take the chooser back from where the person has gone since", async () => {
    const user = userEvent.setup();
    let answerTheFirst = () => {};
    const theFirstAnswers = new Promise<void>((resolve) => {
      answerTheFirst = resolve;
    });
    const asked = connect({
      machine: MAC,
      says: "everything",
      roots: [MAC_HOME, MAC_DISK],
      held: { "/Users/ada": [theFirstAnswers] },
    });

    render(<ExecutionTargetPicker />);
    await openTheChooser(user, MAC);
    await waitFor(() => expect(asked).toEqual(["Computer", "/Users/ada"]));

    // The person closes the chooser and opens it again, which asks afresh.
    await user.click(screen.getByRole("button", { name: "Cancel" }));
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    await user.click(screen.getByRole("button", { name: "Choose folder" }));
    await screen.findByText("/Users/ada");
    await user.click(screen.getByRole("button", { name: "Projects" }));
    await screen.findByText("/Users/ada/Projects");

    answerTheFirst();
    await theLateAnswerHasArrived();

    expect(screen.getByText("/Users/ada/Projects")).toBeDefined();
    expect(path()).toEqual(["Computer", "ada", "Projects"]);
    expect(asked).toEqual([
      "Computer",
      "/Users/ada",
      "Computer",
      "/Users/ada",
      "/Users/ada/Projects",
    ]);
  });

  it("does not show one computer's home folder on another", async () => {
    const user = userEvent.setup();
    let answerTheMac = () => {};
    const macAnswers = new Promise<void>((resolve) => {
      answerTheMac = resolve;
    });
    const askedOfTheMac = connect({
      machine: MAC,
      says: "everything",
      roots: [MAC_HOME, MAC_DISK],
      held: { "/Users/ada": [macAnswers] },
    });
    connect({
      machine: WINDOWS,
      says: "everything",
      roots: [WINDOWS_HOME, WINDOWS_DISK],
    });
    server.use(
      http.get(EXECUTORS_URL, () =>
        HttpResponse.json({ executors: [MAC, WINDOWS] }),
      ),
    );

    render(<ExecutionTargetPicker />);
    await user.click(screen.getByRole("button", { name: "Run on: Cloud" }));
    await user.click(
      await screen.findByRole("menuitemradio", { name: "Laptop, macOS" }),
    );
    await screen.findByRole("dialog", { name: "Choose a Folder on Laptop" });
    // The Mac's home folder has been asked for, and does not answer.
    await waitFor(() =>
      expect(askedOfTheMac).toEqual(["Computer", "/Users/ada"]),
    );

    // The person gives up on it and chooses the other computer.
    await user.click(screen.getByRole("button", { name: "Cancel" }));
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    await user.click(screen.getByRole("button", { name: /^Run on: Laptop/ }));
    await user.click(
      await screen.findByRole("menuitemradio", {
        name: "Workstation, Windows",
      }),
    );
    await screen.findByRole("dialog", {
      name: "Choose a Folder on Workstation",
    });
    await screen.findByText("C:\\Users\\ada");
    expect(folderNames()).toEqual([".vscode", "Documents"]);

    answerTheMac();
    await theLateAnswerHasArrived();

    expect(screen.getByText("C:\\Users\\ada")).toBeDefined();
    expect(screen.queryByText("/Users/ada")).toBeNull();
    expect(path()).toEqual(["Computer", "ada"]);
    expect(folderNames()).toEqual([".vscode", "Documents"]);
    expect(
      screen.getByRole("dialog", { name: "Choose a Folder on Workstation" }),
    ).toBeDefined();
  });
});

describe("hidden folders in the folder chooser", () => {
  it("leaves out what the computer says is hidden, until asked", async () => {
    const user = userEvent.setup();
    const asked = connect({
      machine: WINDOWS,
      says: "everything",
      roots: [WINDOWS_HOME, WINDOWS_DISK],
    });

    render(<ExecutionTargetPicker />);
    await openTheChooser(user, WINDOWS);
    await screen.findByText("C:\\Users\\ada");

    // By the computer's word, not by the name: on Windows `.vscode` shows.
    expect(folderNames()).toEqual([".vscode", "Documents"]);
    expect(showHidden().getAttribute("aria-checked")).toBe("false");
    // In the bottom bar, after New Folder and ahead of the two buttons.
    expect(bottomBar()).toEqual([
      "New Folder",
      "switch: Show hidden folders",
      "Cancel",
      "Use This Folder",
    ]);

    await user.click(showHidden());

    expect(folderNames()).toEqual([".vscode", "AppData", "Documents"]);
    expect(showHidden().getAttribute("aria-checked")).toBe("true");
    // Shown from what was already listed: the computer is not asked again.
    expect(asked).toEqual(["Computer", "C:\\Users\\ada"]);

    await user.click(showHidden());

    expect(folderNames()).toEqual([".vscode", "Documents"]);
  });

  it("is switched from the keyboard, and keeps the focus while the list changes", async () => {
    const user = userEvent.setup();
    connect({ machine: MAC, says: "everything", roots: [MAC_HOME] });

    render(<ExecutionTargetPicker />);
    await openTheChooser(user, MAC);
    await screen.findByText("/Users/ada");
    showHidden().focus();
    await user.keyboard(" ");

    expect(folderNames()).toEqual([
      ".config",
      ".ssh",
      "Documents",
      "Library",
      "Projects",
    ]);
    expect(document.activeElement).toBe(showHidden());

    await user.keyboard("{Enter}");

    expect(folderNames()).toEqual(["Documents", "Projects"]);
    expect(document.activeElement).toBe(showHidden());
  });

  it("goes by a leading dot on a Mac whose app does not say what is hidden yet", async () => {
    const user = userEvent.setup();
    connect({ machine: MAC, says: "neither", roots: [MAC_HOME] });

    render(<ExecutionTargetPicker />);
    await openTheChooser(user, MAC);
    await screen.findByText("/Users/ada");

    // `Library` shows until that Mac's app updates: only it can read the flag.
    expect(folderNames()).toEqual(["Documents", "Library", "Projects"]);

    await user.click(showHidden());

    expect(folderNames()).toEqual([
      ".config",
      ".ssh",
      "Documents",
      "Library",
      "Projects",
    ]);
  });

  it("shows every folder, and no switch, on a Windows computer whose app does not say yet", async () => {
    const user = userEvent.setup();
    connect({
      machine: WINDOWS,
      says: "neither",
      roots: [WINDOWS_HOME, WINDOWS_DISK],
    });

    render(<ExecutionTargetPicker />);
    await openTheChooser(user, WINDOWS);
    await screen.findByText("C:\\Users\\ada");

    expect(folderNames()).toEqual([".vscode", "AppData", "Documents"]);
    expect(screen.queryByRole("switch")).toBeNull();
    expect(bottomBar()).toEqual(["New Folder", "Cancel", "Use This Folder"]);
  });

  // The computers are checked every few seconds while the chooser is open, so
  // these two states come and go with the checks: the chooser is given them
  // here rather than raced for.
  it.each([
    ["are still being looked for", { isLoadingMachines: true }],
    ["could not be checked", { isMachinesError: true }],
  ])(
    "has no switch in the bar while the computers %s",
    async (_what, state) => {
      const asked = connect({
        machine: MAC,
        says: "everything",
        roots: [MAC_HOME],
      });

      render(
        <LocalFolderPicker
          isOpen
          machines={[MAC]}
          selectedMachineID={MAC.machine_id}
          selectedMachineLabel={MAC.display_name}
          isLoadingMachines={false}
          isMachinesError={false}
          isRefreshingMachines={false}
          onOpenChange={() => {}}
          onRefreshMachines={() => {}}
          onSelectDirectory={() => {}}
          onStale={() => {}}
          {...state}
        />,
      );

      await screen.findByRole("dialog", { name: "Choose a Folder on Laptop" });
      expect(bottomBar()).toEqual(["Cancel", "Use This Folder"]);
      await waitFor(() => expect(asked).toContain("/Users/ada"));
      expect(bottomBar()).toEqual(["Cancel", "Use This Folder"]);
    },
  );

  it("is off at Computer, where nothing is hidden, and keeps its place in the bar", async () => {
    const user = userEvent.setup();
    connect({
      machine: MAC,
      says: "everything",
      roots: [MAC_HOME, MAC_DISK],
    });

    render(<ExecutionTargetPicker />);
    await openTheChooser(user, MAC);
    await screen.findByText("/Users/ada");
    const inAFolder = bottomBar();
    expect(showHidden()).toHaveProperty("disabled", false);
    await user.click(showHidden());
    await user.click(
      screen.getByRole("button", { name: "Go to parent folder" }),
    );

    await waitFor(() => expect(path()).toEqual(["Computer"]));
    expect(showHidden()).toHaveProperty("disabled", true);
    expect(bottomBar()).toEqual(inAFolder);
    // It can't be changed there, and is as it was left in a folder again.
    await user.click(showHidden());
    expect(showHidden().getAttribute("aria-checked")).toBe("true");
    await user.click(screen.getByRole("button", { name: "ada" }));

    await screen.findByText("/Users/ada");
    expect(showHidden()).toHaveProperty("disabled", false);
    expect(folderNames()).toContain(".ssh");
  });

  it("is off again the next time the chooser opens", async () => {
    const user = userEvent.setup();
    connect({ machine: MAC, says: "everything", roots: [MAC_HOME] });

    render(<ExecutionTargetPicker />);
    await openTheChooser(user, MAC);
    await screen.findByText("/Users/ada");
    await user.click(showHidden());
    expect(folderNames()).toContain(".ssh");
    await user.click(screen.getByRole("button", { name: "Use This Folder" }));
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());

    await user.click(screen.getByRole("button", { name: /^Folder: / }));
    await screen.findByText("/Users/ada");

    expect(showHidden().getAttribute("aria-checked")).toBe("false");
    expect(folderNames()).toEqual(["Documents", "Projects"]);
  });

  it("stays on from folder to folder while the chooser is open", async () => {
    const user = userEvent.setup();
    connect({ machine: MAC, says: "everything", roots: [MAC_HOME] });

    render(<ExecutionTargetPicker />);
    await openTheChooser(user, MAC);
    await screen.findByText("/Users/ada");
    await user.click(showHidden());
    await user.click(screen.getByRole("button", { name: "Projects" }));

    expect(await screen.findByText("/Users/ada/Projects")).toBeDefined();
    expect(folderNames()).toEqual([".git"]);
    expect(showHidden().getAttribute("aria-checked")).toBe("true");
  });

  it("says so when a folder has only hidden folders, and when it has none", async () => {
    const user = userEvent.setup();
    connect({ machine: MAC, says: "everything", roots: [MAC_HOME] });

    render(<ExecutionTargetPicker />);
    await openTheChooser(user, MAC);
    await screen.findByText("/Users/ada");
    await user.click(screen.getByRole("button", { name: "Projects" }));

    expect(
      await screen.findByText("This folder has only hidden folders."),
    ).toBeDefined();
    expect(screen.queryByText("This folder has no subfolders.")).toBeNull();
    // A folder with only hidden folders in it can still be the one to use.
    expect(
      screen.getByRole("button", { name: "Use This Folder" }),
    ).toHaveProperty("disabled", false);

    await user.click(showHidden());

    expect(folderNames()).toEqual([".git"]);
    expect(
      screen.queryByText("This folder has only hidden folders."),
    ).toBeNull();

    await user.click(screen.getByRole("button", { name: ".git" }));

    expect(
      await screen.findByText("This folder has no subfolders."),
    ).toBeDefined();
  });

  it("lists a home folder whose own name begins with a dot at Computer", async () => {
    const user = userEvent.setup();
    const home = { name: ".service", path: "/var/lib/.service" };
    connect({ machine: LINUX, says: "neither", roots: [home] });

    render(<ExecutionTargetPicker />);
    await openTheChooser(user, LINUX);
    await screen.findByText("/var/lib/.service");
    await user.click(screen.getByRole("button", { name: "Computer roots" }));

    await waitFor(() => expect(path()).toEqual(["Computer"]));
    expect(folderNames()).toEqual([".service"]);
  });

  it("still offers the next page when every folder listed so far is hidden", async () => {
    const user = userEvent.setup();
    connect({
      machine: MAC,
      says: "everything",
      roots: [MAC_HOME],
      // `.config` and `.ssh` fill the first page.
      pageSize: { "/Users/ada": 2 },
    });

    render(<ExecutionTargetPicker />);
    await openTheChooser(user, MAC);
    await screen.findByText("/Users/ada");

    expect(folderNames()).toEqual([]);
    expect(
      screen.queryByText("This folder has only hidden folders."),
    ).toBeNull();
    await user.click(screen.getByRole("button", { name: "Load More Folders" }));

    await waitFor(() => expect(folderNames()).toEqual(["Documents"]));
  });
});
