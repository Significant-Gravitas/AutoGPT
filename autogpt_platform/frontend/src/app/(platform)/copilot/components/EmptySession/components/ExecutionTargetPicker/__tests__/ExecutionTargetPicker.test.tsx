import { useCopilotUIStore } from "@/app/(platform)/copilot/store";
import type { WindowsApp } from "@/app/api/local-pc/windows-app/helpers";
import { server } from "@/mocks/mock-server";
import { environment } from "@/services/environment";
import { Key, storage } from "@/services/storage/local-storage";
import {
  act,
  fireEvent,
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";
import { Copy01Icon, Tick02Icon } from "@hugeicons/core-free-icons";
import type { IconSvgElement } from "@hugeicons/react";
import { notifyManager, QueryClient } from "@tanstack/react-query";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { ExecutionTargetPicker } from "../ExecutionTargetPicker";

const EXECUTORS_URL = "http://localhost:3000/api/proxy/api/copilot/executors";
const DIRECTORIES_URL =
  "http://localhost:3000/api/proxy/api/copilot/executors/machine-1/directories";
const WINDOWS_APP_URL = "http://localhost:3000/api/local-pc/windows-app";
const NEWEST_WINDOWS_APP =
  "https://github.com/Significant-Gravitas/AutoGPT/releases/latest/download/AutoGPTLocalPC-win-x64-Setup.exe";
const RELEASED_WINDOWS_APP =
  "https://github.com/Significant-Gravitas/AutoGPT/releases/download/autogpt-platform-beta-v0.12.3/AutoGPTLocalPC-win-x64-Setup.exe";
const NO_WINDOWS_APP_YET =
  "The newest AutoGPT release has no Windows app to download yet. This card looks again by itself and shows the download when a release has it. Until then, see Other ways to install below.";
const MAC_APP_IS_COMING =
  "The Mac app is coming. Until then, AutoGPT can be installed on a Mac from a terminal.";
const WHAT_THE_COMMAND_DOES =
  "It installs AutoGPT, opens your browser to sign in, and sets it to start when you log in.";

const CONNECTED_BEFORE = "Connected this PC to another AutoGPT before?";
const WHY_IT_MAY_CONNECT_ELSEWHERE = String.raw`The app connects to the AutoGPT its settings file names, which on this PC may still be the other one. Before you open the app, run this in PowerShell. It writes this AutoGPT's address into that file (%APPDATA%\autogpt-local-executor\config.toml) and keeps anything else that is in it.`;
const IF_IT_IS_RUNNING =
  "If the app is already running, choose Quit in its icon's menu, then open it again.";

const WINDOWS_PC =
  "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36";
const IN_FROM_A_TERMINAL = "Install from a terminal";
const COPY_COMMAND = "Copy command";
const MAC =
  "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.1 Safari/605.1.15";

const MACHINE = {
  machine_id: "machine-1",
  connection_id: "connection-1",
  display_name: "Workstation",
  platform: "windows",
  arch: "x86_64",
  shim_version: "0.2.0",
  capabilities: ["files", "shell"],
};

vi.mock("@/lib/auth/hooks/useAuth", () => ({
  useAuth: () => ({ user: { id: "user-1" } }),
}));

function resetTargetStore() {
  useCopilotUIStore.setState({
    newChatExecutionTarget: { kind: "cloud" },
    isExecutionTargetPickerOpen: false,
    executionTargetError: null,
  });
}

function mockMachines(executors = [MACHINE]) {
  server.use(http.get(EXECUTORS_URL, () => HttpResponse.json({ executors })));
}

describe("ExecutionTargetPicker", () => {
  beforeEach(() => {
    resetTargetStore();
    storage.set(Key.COPILOT_LOCAL_PC_WARNING_ACKED, "user-1");
  });

  afterEach(() => {
    storage.clean(Key.COPILOT_LOCAL_PC_WARNING_ACKED);
    resetTargetStore();
    vi.restoreAllMocks();
  });

  it("defaults to Cloud and chooses a computer with the keyboard", async () => {
    const user = userEvent.setup();
    mockMachines();
    server.use(
      http.post(DIRECTORIES_URL, () =>
        HttpResponse.json({
          connection_id: "connection-1",
          browse_id: "browse-1",
          current: null,
          parent_ref: null,
          entries: [],
          truncated: false,
          expires_at: "2026-07-10T18:00:00Z",
        }),
      ),
    );

    render(<ExecutionTargetPicker />);

    const trigger = screen.getByRole("button", { name: "Run on: Cloud" });
    trigger.focus();
    await user.keyboard("{Enter}");
    const cloud = await screen.findByRole("menuitemradio", { name: "Cloud" });
    await waitFor(() => expect(document.activeElement).toBe(cloud));
    // Down to the computer, which the menu lists once the check is back.
    await screen.findByRole("menuitemradio", { name: "Workstation, Windows" });
    await user.keyboard("{ArrowDown}");
    expect(document.activeElement).toBe(
      screen.getByRole("menuitemradio", { name: "Workstation, Windows" }),
    );
    await user.keyboard("{Enter}");

    expect(
      await screen.findByRole("dialog", {
        name: "Choose a Folder on Workstation",
      }),
    ).toBeDefined();
    expect(useCopilotUIStore.getState().newChatExecutionTarget).toMatchObject({
      kind: "local",
      machineID: "machine-1",
    });
  });

  it("browses remote folders and requires explicit folder confirmation", async () => {
    const user = userEvent.setup();
    mockMachines();
    const requests: Array<Record<string, unknown>> = [];
    server.use(
      http.post(DIRECTORIES_URL, async ({ request }) => {
        const body = (await request.json()) as Record<string, unknown>;
        requests.push(body);
        if (body.directory_ref === "projects-ref") {
          return HttpResponse.json({
            connection_id: "connection-1",
            browse_id: "browse-1",
            current: {
              directory_ref: "projects-ref",
              name: "Projects",
              path: "C:\\Users\\Ada\\Projects",
            },
            parent_ref: null,
            entries: [
              {
                directory_ref: "autogpt-ref",
                name: "AutoGPT",
                path: "C:\\Users\\Ada\\Projects\\AutoGPT",
              },
            ],
            truncated: false,
            expires_at: "2026-07-10T18:00:00Z",
          });
        }
        return HttpResponse.json({
          connection_id: "connection-1",
          browse_id: "browse-1",
          current: null,
          parent_ref: null,
          entries: [
            {
              directory_ref: "projects-ref",
              name: "Projects",
              path: "C:\\Users\\Ada\\Projects",
            },
          ],
          truncated: false,
          expires_at: "2026-07-10T18:00:00Z",
        });
      }),
    );

    render(<ExecutionTargetPicker />);
    await chooseLocalPC(user);
    await user.click(await screen.findByRole("button", { name: "Projects" }));

    expect(await screen.findByText("C:\\Users\\Ada\\Projects")).toBeDefined();
    expect(
      (
        screen.getByRole("button", {
          name: "Use This Folder",
        }) as HTMLButtonElement
      ).disabled,
    ).toBe(false);
    await user.click(screen.getByRole("button", { name: "Use This Folder" }));

    expect(useCopilotUIStore.getState().newChatExecutionTarget).toEqual({
      kind: "local",
      machineID: "machine-1",
      machineLabel: "Workstation",
      connectionID: "connection-1",
      browseID: "browse-1",
      directoryRef: "projects-ref",
      displayPath: "C:\\Users\\Ada\\Projects",
    });
    expect(requests).toEqual([
      {
        expected_connection_id: "connection-1",
        browse_id: null,
        directory_ref: null,
      },
      {
        expected_connection_id: "connection-1",
        browse_id: "browse-1",
        directory_ref: "projects-ref",
      },
    ]);
  });

  it("loads another host-owned page of folders", async () => {
    const user = userEvent.setup();
    mockMachines();
    const requests: Array<Record<string, unknown>> = [];
    server.use(
      http.post(DIRECTORIES_URL, async ({ request }) => {
        const body = (await request.json()) as Record<string, unknown>;
        requests.push(body);
        if (body.cursor === "next-page") {
          return HttpResponse.json({
            connection_id: "connection-1",
            browse_id: "browse-1",
            current: {
              directory_ref: "home-ref",
              name: "Home",
              path: "C:\\Users\\Ada",
            },
            parent_ref: null,
            entries: [
              {
                directory_ref: "second-ref",
                name: "Second Page",
                path: "C:\\Users\\Ada\\Second Page",
              },
            ],
            next_cursor: null,
            truncated: false,
            expires_at: 1,
          });
        }
        if (body.directory_ref === "home-ref") {
          return HttpResponse.json({
            connection_id: "connection-1",
            browse_id: "browse-1",
            current: {
              directory_ref: "home-ref",
              name: "Home",
              path: "C:\\Users\\Ada",
            },
            parent_ref: null,
            entries: [
              {
                directory_ref: "first-ref",
                name: "First Page",
                path: "C:\\Users\\Ada\\First Page",
              },
            ],
            next_cursor: "next-page",
            truncated: false,
            expires_at: 1,
          });
        }
        return HttpResponse.json({
          connection_id: "connection-1",
          browse_id: "browse-1",
          current: null,
          parent_ref: null,
          entries: [
            {
              directory_ref: "home-ref",
              name: "Home",
              path: "C:\\Users\\Ada",
            },
          ],
          next_cursor: null,
          truncated: false,
          expires_at: 1,
        });
      }),
    );

    render(<ExecutionTargetPicker />);
    await chooseLocalPC(user);
    await user.click(await screen.findByRole("button", { name: "Home" }));
    await user.click(
      await screen.findByRole("button", { name: "Load More Folders" }),
    );

    expect(
      await screen.findByRole("button", { name: "First Page" }),
    ).toBeDefined();
    expect(screen.getByRole("button", { name: "Second Page" })).toBeDefined();
    expect(requests.at(-1)).toMatchObject({
      browse_id: "browse-1",
      directory_ref: "home-ref",
      cursor: "next-page",
    });
  });

  it("retries a failed page without reloading the folder", async () => {
    const user = userEvent.setup();
    mockMachines();
    const requests: Array<Record<string, unknown>> = [];
    let failNextPage = true;
    const home = {
      directory_ref: "home-ref",
      name: "Home",
      path: "C:\\Users\\Ada",
    };
    server.use(
      http.post(DIRECTORIES_URL, async ({ request }) => {
        const body = (await request.json()) as Record<string, unknown>;
        requests.push(body);
        if (body.cursor === "next-page") {
          if (failNextPage) {
            failNextPage = false;
            return HttpResponse.json({ detail: "busy" }, { status: 503 });
          }
          return HttpResponse.json({
            connection_id: "connection-1",
            browse_id: "browse-1",
            current: home,
            parent_ref: null,
            entries: [
              {
                directory_ref: "second-ref",
                name: "Second Page",
                path: "C:\\Users\\Ada\\Second Page",
              },
            ],
            next_cursor: null,
            truncated: false,
            expires_at: 1,
          });
        }
        if (body.directory_ref === "home-ref") {
          return HttpResponse.json({
            connection_id: "connection-1",
            browse_id: "browse-1",
            current: home,
            parent_ref: null,
            entries: [
              {
                directory_ref: "first-ref",
                name: "First Page",
                path: "C:\\Users\\Ada\\First Page",
              },
            ],
            next_cursor: "next-page",
            truncated: false,
            expires_at: 1,
          });
        }
        return HttpResponse.json({
          connection_id: "connection-1",
          browse_id: "browse-1",
          current: null,
          parent_ref: null,
          entries: [home],
          next_cursor: null,
          truncated: false,
          expires_at: 1,
        });
      }),
    );

    render(<ExecutionTargetPicker />);
    await chooseLocalPC(user);
    await user.click(await screen.findByRole("button", { name: "Home" }));
    await user.click(
      await screen.findByRole("button", { name: "Load More Folders" }),
    );
    await user.click(await screen.findByRole("button", { name: "Retry" }));

    expect(
      await screen.findByRole("button", { name: "Second Page" }),
    ).toBeDefined();
    expect(screen.getByRole("button", { name: "First Page" })).toBeDefined();
    expect(requests.slice(-2)).toEqual([
      expect.objectContaining({ cursor: "next-page" }),
      expect.objectContaining({ cursor: "next-page" }),
    ]);
  });

  it("teaches setup and keeps polling when no computer is connected", async () => {
    const user = userEvent.setup();
    mockMachines([]);
    servedAt("http://localhost:3000", "http://localhost:8006/api");

    render(<ExecutionTargetPicker />);
    await openTheSetupSteps(user);

    const card = screen.getByRole("region", { name: "Connect a Computer" });
    // The tests run in a browser that says it is on Linux.
    expect(chosenSystem()).toBe("Linux");
    expect(screen.getByText("Paste this into a terminal:")).toBeDefined();
    expect(
      screen.getByText(
        "curl -fsSL --max-redirs 0 http://localhost:3000/install.sh | sh",
      ),
    ).toBeDefined();
    expect(screen.getByText(WHAT_THE_COMMAND_DOES)).toBeDefined();
    expect(actionsOnTheTab()).toEqual({ commands: 1, links: [] });
    // On Linux the command is there at once, with nothing to open first.
    expect(
      screen.queryByRole("button", { name: IN_FROM_A_TERMINAL }),
    ).toBeNull();
    expect(screen.getByRole("button", { name: COPY_COMMAND })).toBeDefined();
    // Nothing has to be installed first, so the card names nothing to install.
    expect(card.textContent).not.toMatch(/Python|Git required|pipx/);
    expect(
      within(card)
        .getByRole("link", { name: "Other ways to install" })
        .getAttribute("href"),
    ).toBe(
      "https://github.com/Significant-Gravitas/AutoGPT/blob/dev/local_executor/README.md#install-alpha",
    );
    expect(
      screen.getByText(
        "Install AutoGPT on the Mac, Windows PC, or Linux computer you want it to use. It connects securely to AutoGPT, so you can choose its folders here even when this chat is open on another device.",
      ),
    ).toBeDefined();
    expect(screen.getByRole("button", { name: "Check Again" })).toBeDefined();
  });

  it.each([
    [
      "the hosted AutoGPT",
      "https://platform.agpt.co",
      "https://backend.agpt.co/api",
    ],
    [
      "a self-hosted AutoGPT",
      "https://autogpt.example.com",
      "https://api.example.com/api",
    ],
  ])(
    "gives %s the one command over HTTPS, with nothing after sh",
    async (_case, origin, apiURL) => {
      const user = userEvent.setup();
      mockMachines([]);
      servedAt(origin, apiURL);

      render(<ExecutionTargetPicker />);
      await openTheSetupSteps(user);

      for (const system of ["Linux", "macOS"]) {
        await showTheCommandFor(user, system);

        expect(
          screen.getByText(`curl -fsSL ${origin}/install.sh | sh`),
        ).toBeDefined();
        expect(actionsOnTheTab()).toEqual({ commands: 1, links: [] });
        expect(screen.queryByText(/reached over plain HTTP/)).toBeNull();
      }
    },
  );

  it("offers nothing on a deployment reached over plain HTTP, which a computer refuses to connect to", async () => {
    const user = userEvent.setup();
    mockMachines([]);
    servedAt("http://autogpt.lan:3000", "http://autogpt.lan:8006/api");
    const asked = mockWindowsApp({
      state: "available",
      url: RELEASED_WINDOWS_APP,
    });

    render(<ExecutionTargetPicker />);
    await openTheSetupSteps(user);

    const card = screen.getByRole("region", { name: "Connect a Computer" });
    for (const system of ["Linux", "macOS", "Windows"]) {
      await user.click(screen.getByRole("tab", { name: system }));

      expect(chosenSystem()).toBe(system);
      expect(
        screen.getByText(
          "This AutoGPT is reached over plain HTTP. A computer can only connect over HTTPS, unless AutoGPT runs on that same computer.",
        ),
      ).toBeDefined();
      // No script is piped to a shell, no app is downloaded, and no file is
      // written to point one at this deployment.
      expect(actionsOnTheTab()).toEqual({ commands: 0, links: [] });
      expect(card.textContent).not.toMatch(
        /install\.sh|Paste this|WriteAllLines|Point the app|Open the file|Mac app is coming|executor/,
      );
      // Nothing to open, and nothing to copy.
      expect(
        within(card)
          .getAllByRole("button")
          .map((button) => button.textContent),
      ).toEqual(["Check Again"]);
      // The other ways refuse plain HTTP to another computer too.
      expect(within(card).queryAllByRole("link")).toEqual([]);
    }
    expect(asked).not.toHaveBeenCalled();
  });

  it("opens on Windows with the app to download, and nothing else to do", async () => {
    const user = userEvent.setup();
    mockMachines([]);
    readOn(WINDOWS_PC);
    servedAt("https://platform.agpt.co", "https://backend.agpt.co/api");
    mockWindowsApp({ state: "available", url: RELEASED_WINDOWS_APP });

    render(<ExecutionTargetPicker />);
    await openTheSetupSteps(user);

    expect(chosenSystem()).toBe("Windows");
    const download = await screen.findByRole("link", {
      name: "Download for Windows",
    });
    expect(download.getAttribute("href")).toBe(RELEASED_WINDOWS_APP);
    expect(
      screen.getByText(
        "Open the file. AutoGPT installs, starts, and asks you to sign in. After that it starts with Windows and stays connected.",
      ),
    ).toBeDefined();
    const tab = screen.getByRole("tabpanel");
    expect(tab.textContent).toContain(
      "The app is not signed yet, so Windows asks before it opens the file: choose More info, then Run anyway.",
    );
    // On the hosted AutoGPT the app needs pointing nowhere, on a PC that
    // was never pointed anywhere else: the line for one that was is folded
    // away, and is the last thing on the tab.
    expect(actionsOnTheTab()).toEqual({
      commands: 0,
      links: ["Download for Windows"],
    });
    expect(screen.queryByText("Point the app at this AutoGPT")).toBeNull();
    const before = screen.getByRole("button", { name: CONNECTED_BEFORE });
    expect(before.getAttribute("aria-expanded")).toBe("false");
    expect(tab.textContent?.endsWith(CONNECTED_BEFORE)).toBe(true);
    expect(
      within(tab)
        .getAllByRole("button")
        .map((button) => button.textContent),
    ).toEqual([CONNECTED_BEFORE]);
    // A person installs an app: none of the command line's words on the way.
    expect(tab.textContent).not.toMatch(
      /shim|daemon|executor|token|setup|velopack|terminal|powershell/i,
    );
  });

  it.each([
    [
      "the hosted AutoGPT",
      "https://platform.agpt.co",
      "https://backend.agpt.co/api",
    ],
    [
      "a self-hosted AutoGPT",
      "https://app.example.com",
      "https://api.example.com/api",
    ],
  ])(
    "offers nothing to press on %s until the answer comes, then the release's own file",
    async (_case, origin, apiURL) => {
      const user = userEvent.setup();
      mockMachines([]);
      readOn(WINDOWS_PC);
      servedAt(origin, apiURL);
      let answer = () => {};
      const answered = new Promise<void>((resolve) => (answer = resolve));
      server.use(
        http.get(WINDOWS_APP_URL, async () => {
          await answered;
          return HttpResponse.json({
            state: "available",
            url: RELEASED_WINDOWS_APP,
          });
        }),
      );

      render(<ExecutionTargetPicker />);
      try {
        await openTheSetupSteps(user);

        const tab = screen.getByRole("tabpanel");
        // No link, shown or hidden: the newest release may have no file for
        // one to lead to. Nothing to run or to open either.
        expect(tab.querySelectorAll("a, button, code")).toHaveLength(0);
        expect(whatTheTabSays()).toBe("");
        // The tab's place is held by the sentence for a release with no
        // app, laid out where nobody sees or hears it, under a placeholder.
        const held = tab.firstElementChild;
        expect(held?.getAttribute("aria-hidden")).toBe("true");
        expect(tab.children).toHaveLength(1);
        expect(held?.textContent).toBe(NO_WINDOWS_APP_YET);
        expect(held?.firstElementChild?.classList.contains("invisible")).toBe(
          true,
        );
        expect(held?.querySelector('[data-slot="skeleton"]')).not.toBeNull();
        // Nothing here is read out when the first answer arrives.
        expect(tab.querySelector("[aria-live]")).toBeNull();
        // The way that needs no answer is there meanwhile.
        expect(
          screen.getByRole("link", { name: "Other ways to install" }),
        ).toBeDefined();
      } finally {
        answer();
      }

      const download = await screen.findByRole("link", {
        name: "Download for Windows",
      });
      expect(download.getAttribute("href")).toBe(RELEASED_WINDOWS_APP);
      const tab = screen.getByRole("tabpanel");
      expect(tab.querySelector('[data-slot="skeleton"]')).toBeNull();
      expect(tab.querySelector('[aria-hidden="true"] p')).toBeNull();
      expect(tab.textContent).not.toContain("no Windows app");
    },
  );

  it("shows the sentence where the placeholder held its place, when the newest release has no app", async () => {
    const user = userEvent.setup();
    mockMachines([]);
    readOn(WINDOWS_PC);
    let answer = () => {};
    const answered = new Promise<void>((resolve) => (answer = resolve));
    server.use(
      http.get(WINDOWS_APP_URL, async () => {
        await answered;
        return HttpResponse.json({ state: "not-yet" });
      }),
    );

    render(<ExecutionTargetPicker />);
    try {
      await openTheSetupSteps(user);
      expect(whatTheTabSays()).toBe("");
    } finally {
      answer();
    }

    await waitFor(() => expect(whatTheTabSays()).toBe(NO_WINDOWS_APP_YET));
    const tab = screen.getByRole("tabpanel");
    // The sentence once, for everyone, and no placeholder left over it.
    expect(tab.textContent).toBe(NO_WINDOWS_APP_YET);
    expect(tab.querySelector('[data-slot="skeleton"]')).toBeNull();
    expect(tab.querySelector('[aria-live="polite"]')?.textContent).toBe(
      NO_WINDOWS_APP_YET,
    );
  });

  it.each([
    [
      "GitHub could not be asked",
      () => HttpResponse.json({ state: "unknown" }),
    ],
    [
      "the deployment's own answer fails",
      () => new HttpResponse(null, { status: 500 }),
    ],
    ["the answer is not one the card knows", () => HttpResponse.text("<html>")],
    [
      "the answer names a file that is not a release's own",
      () =>
        HttpResponse.json({
          state: "available",
          url: "https://example.com/AutoGPTLocalPC-win-x64-Setup.exe",
        }),
    ],
  ])(
    "keeps the link to the newest release when %s",
    async (_case, routeAnswer) => {
      const user = userEvent.setup();
      mockMachines([]);
      readOn(WINDOWS_PC);
      server.use(http.get(WINDOWS_APP_URL, routeAnswer));
      const queryClient = new QueryClient({
        defaultOptions: { queries: { retry: false } },
      });

      render(<ExecutionTargetPicker />, { queryClient });
      await openTheSetupSteps(user);
      await theCardHasHeardAboutTheWindowsApp(queryClient);

      expect(
        screen
          .getByRole("link", { name: "Download for Windows" })
          .getAttribute("href"),
      ).toBe(NEWEST_WINDOWS_APP);
      expect(screen.queryByText(NO_WINDOWS_APP_YET)).toBeNull();
    },
  );

  it.each([
    [
      "the hosted AutoGPT",
      "https://platform.agpt.co",
      "https://backend.agpt.co/api",
    ],
    [
      "a self-hosted AutoGPT",
      "https://app.example.com",
      "https://api.example.com/api",
    ],
  ])(
    "offers no download on %s while the newest release has no Windows app",
    async (_case, origin, apiURL) => {
      const user = userEvent.setup();
      mockMachines([]);
      readOn(WINDOWS_PC);
      servedAt(origin, apiURL);
      mockWindowsApp({ state: "not-yet" });

      render(<ExecutionTargetPicker />);
      await openTheSetupSteps(user);

      await waitFor(() =>
        // With no file to open, nothing says to open one, or to prepare for
        // it: no settings line, shown or folded away.
        expect(whatTheTabSays()).toBe(NO_WINDOWS_APP_YET),
      );
      expect(screen.getByRole("tabpanel").textContent).toBe(NO_WINDOWS_APP_YET);
      expect(actionsOnTheTab()).toEqual({ commands: 0, links: [] });
      expect(
        within(screen.getByRole("tabpanel")).queryAllByRole("button"),
      ).toEqual([]);
      // What the sentence points to is there, under the tabs.
      expect(
        screen.getByRole("link", { name: "Other ways to install" }),
      ).toBeDefined();
    },
  );

  it("looks again by itself, and offers the download once the release has it", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    const user = userEvent.setup({ advanceTimers: vi.advanceTimersByTime });
    mockMachines([]);
    readOn(WINDOWS_PC);
    let released = false;
    const asked = vi.fn();
    server.use(
      http.get(WINDOWS_APP_URL, () => {
        asked();
        return HttpResponse.json(
          released
            ? { state: "available", url: RELEASED_WINDOWS_APP }
            : { state: "not-yet" },
        );
      }),
    );

    try {
      render(<ExecutionTargetPicker />);
      await openTheSetupSteps(user);
      await waitFor(() => expect(whatTheTabSays()).toBe(NO_WINDOWS_APP_YET));
      // The download arrives with no click, so the place it arrives in is
      // one a screen reader is told about, and is there before it changes.
      const announced = screen
        .getByRole("tabpanel")
        .querySelector('[aria-live="polite"]');
      expect(announced?.textContent).toBe(NO_WINDOWS_APP_YET);
      expect(asked).toHaveBeenCalledTimes(1);

      released = true;
      // Only the test moves the clock across the minute.
      vi.setTimerTickMode("manual");
      await act(() => vi.advanceTimersByTimeAsync(59_000));
      expect(asked).toHaveBeenCalledTimes(1);
      await act(() => vi.advanceTimersByTimeAsync(1_000));
      vi.setTimerTickMode("interval");

      const download = await screen.findByRole("link", {
        name: "Download for Windows",
      });
      expect(download.getAttribute("href")).toBe(RELEASED_WINDOWS_APP);
      expect(announced?.contains(download)).toBe(true);
      expect(announced?.isConnected).toBe(true);
      expect(screen.getByRole("tabpanel").textContent).not.toContain(
        "no Windows app",
      );
      expect(asked).toHaveBeenCalledTimes(2);
    } finally {
      vi.useRealTimers();
    }
  });

  it.each([
    [
      "a self-hosted AutoGPT",
      "https://app.example.com",
      "https://api.example.com/api",
      windowsSettingsLine(
        "https://api.example.com",
        "https://app.example.com/auth",
      ),
    ],
    [
      "the hosted backend behind another frontend",
      "https://dev-builder.agpt.co",
      "https://backend.agpt.co/api",
      windowsSettingsLine(
        "https://backend.agpt.co",
        "https://dev-builder.agpt.co/auth",
      ),
    ],
    [
      "the hosted frontend before another backend",
      "https://platform.agpt.co",
      "https://dev-server.agpt.co/api",
      windowsSettingsLine(
        "https://dev-server.agpt.co",
        "https://platform.agpt.co/auth",
      ),
    ],
  ])(
    "first gives the line that points the app at %s",
    async (_case, origin, apiURL, command) => {
      const user = userEvent.setup();
      mockMachines([]);
      readOn(WINDOWS_PC);
      servedAt(origin, apiURL);
      mockWindowsApp({ state: "available", url: RELEASED_WINDOWS_APP });

      render(<ExecutionTargetPicker />);
      await openTheSetupSteps(user);

      const settings = await screen.findByText("Point the app at this AutoGPT");
      expect(
        screen.getByText(
          String.raw`The app connects to the hosted AutoGPT unless a settings file names another. Before you open it, run this in PowerShell. It writes this AutoGPT's address into that file (%APPDATA%\autogpt-local-executor\config.toml) and keeps anything else that is in it.`,
        ),
      ).toBeDefined();
      expect(screen.getByText(command)).toBeDefined();
      expect(actionsOnTheTab()).toEqual({
        commands: 1,
        links: ["Download for Windows"],
      });
      // The file has to be written before the app is opened.
      const download = screen.getByRole("link", {
        name: "Download for Windows",
      });
      expect(
        settings.compareDocumentPosition(download) &
          Node.DOCUMENT_POSITION_FOLLOWING,
      ).toBeTruthy();
      expect(
        screen.getByText(command).compareDocumentPosition(download) &
          Node.DOCUMENT_POSITION_FOLLOWING,
      ).toBeTruthy();
      // The line is on the tab already, open: nothing is folded away here.
      expect(
        screen.queryByRole("button", { name: CONNECTED_BEFORE }),
      ).toBeNull();
    },
  );

  it("folds away, on the hosted AutoGPT, the line for a PC that was connected to another one", async () => {
    const user = userEvent.setup();
    mockMachines([]);
    readOn(WINDOWS_PC);
    servedAt("https://platform.agpt.co", "https://backend.agpt.co/api");
    mockWindowsApp({ state: "available", url: RELEASED_WINDOWS_APP });
    const command = windowsSettingsLine(
      "https://backend.agpt.co",
      "https://platform.agpt.co/auth",
    );

    render(<ExecutionTargetPicker />);
    await openTheSetupSteps(user);

    const download = await screen.findByRole("link", {
      name: "Download for Windows",
    });
    const before = screen.getByRole("button", { name: CONNECTED_BEFORE });
    // Shut, with nothing of the line on the page, and below the download
    // and both of its sentences.
    expect(before.getAttribute("aria-expanded")).toBe("false");
    expect(screen.queryByText(command)).toBeNull();
    expect(screen.queryByRole("button", { name: COPY_COMMAND })).toBeNull();
    for (const above of [
      download,
      screen.getByText(/^Open the file\./),
      screen.getByText(/^The app is not signed yet/),
    ]) {
      expect(
        above.compareDocumentPosition(before) &
          Node.DOCUMENT_POSITION_FOLLOWING,
      ).toBeTruthy();
    }

    // What a person opens themselves is not read out to them unasked: the
    // line is outside the part of the tab whose changes a screen reader is
    // told of, and opening it changes nothing there.
    const announced = screen
      .getByRole("tabpanel")
      .querySelector('[aria-live="polite"]');
    expect(announced?.contains(download)).toBe(true);
    expect(announced?.contains(before)).toBe(false);
    const saidBefore = announced?.innerHTML;

    await user.click(before);

    expect(before.getAttribute("aria-expanded")).toBe("true");
    expect(announced?.innerHTML).toBe(saidBefore);
    const opened = document.getElementById(
      before.getAttribute("aria-controls") ?? "",
    );
    expect(announced?.contains(opened)).toBe(false);
    expect(opened?.textContent).toBe(
      `${WHY_IT_MAY_CONNECT_ELSEWHERE}${command}${IF_IT_IS_RUNNING}`,
    );
    expect(screen.getByText(WHY_IT_MAY_CONNECT_ELSEWHERE)).toBeDefined();
    expect(actionsOnTheTab()).toEqual({
      commands: 1,
      links: ["Download for Windows"],
    });
    // The download stays where it was, above.
    expect(
      download.compareDocumentPosition(screen.getByText(command)) &
        Node.DOCUMENT_POSITION_FOLLOWING,
    ).toBeTruthy();

    await user.click(
      within(opened as HTMLElement).getByRole("button", { name: COPY_COMMAND }),
    );
    expect(await navigator.clipboard.readText()).toBe(command);
  });

  it("opens and folds that line with the keyboard", async () => {
    const user = userEvent.setup();
    mockMachines([]);
    readOn(WINDOWS_PC);
    servedAt("https://platform.agpt.co", "https://backend.agpt.co/api");
    mockWindowsApp({ state: "available", url: RELEASED_WINDOWS_APP });

    render(<ExecutionTargetPicker />);
    await openTheSetupSteps(user);

    const before = await screen.findByRole("button", {
      name: CONNECTED_BEFORE,
    });
    before.focus();
    await user.keyboard("{Enter}");
    expect(before.getAttribute("aria-expanded")).toBe("true");
    expect(screen.getByText(WHY_IT_MAY_CONNECT_ELSEWHERE)).toBeDefined();
    expect(screen.getByRole("button", { name: COPY_COMMAND })).toBeDefined();

    await user.keyboard(" ");
    expect(before.getAttribute("aria-expanded")).toBe("false");
    expect(screen.queryByText(WHY_IT_MAY_CONNECT_ELSEWHERE)).toBeNull();
    expect(screen.queryByRole("button", { name: COPY_COMMAND })).toBeNull();
  });

  it.each(["Linux", "macOS"])(
    "has no such line on the %s tab of the hosted AutoGPT",
    async (system) => {
      const user = userEvent.setup();
      mockMachines([]);
      servedAt("https://platform.agpt.co", "https://backend.agpt.co/api");

      render(<ExecutionTargetPicker />);
      await openTheSetupSteps(user);
      await showTheCommandFor(user, system);

      expect(screen.getByText("Paste this into a terminal:")).toBeDefined();
      expect(
        screen.queryByRole("button", { name: CONNECTED_BEFORE }),
      ).toBeNull();
    },
  );

  it("opens on macOS on a Mac, with the app coming and the command folded away", async () => {
    const user = userEvent.setup();
    mockMachines([]);
    readOn(MAC);
    servedAt("https://app.example.com", "https://api.example.com/api");
    const asked = mockWindowsApp({
      state: "available",
      url: RELEASED_WINDOWS_APP,
    });
    const command = "curl -fsSL https://app.example.com/install.sh | sh";

    render(<ExecutionTargetPicker />);
    await openTheSetupSteps(user);

    const card = screen.getByRole("region", { name: "Connect a Computer" });
    expect(chosenSystem()).toBe("macOS");
    expect(screen.getByText(MAC_APP_IS_COMING)).toBeDefined();
    const terminal = screen.getByRole("button", {
      name: IN_FROM_A_TERMINAL,
    });
    expect(terminal.getAttribute("aria-expanded")).toBe("false");
    // No command anywhere on the card until a person asks for it.
    expect(actionsOnTheTab()).toEqual({ commands: 0, links: [] });
    expect(card.querySelector("code")).toBeNull();
    expect(card.textContent).not.toMatch(/curl|install\.sh|Paste this/);
    expect(screen.queryByRole("button", { name: COPY_COMMAND })).toBeNull();
    // Nothing asks about the Windows app until its tab is shown.
    expect(asked).not.toHaveBeenCalled();

    await user.click(terminal);

    expect(terminal.getAttribute("aria-expanded")).toBe("true");
    expect(screen.getByText(MAC_APP_IS_COMING)).toBeDefined();
    const opened = whatTheCommandLineShows();
    expect(opened).toEqual({
      label: "Paste this into a terminal:",
      command,
      copy: COPY_COMMAND,
      does: WHAT_THE_COMMAND_DOES,
    });
    expect(actionsOnTheTab()).toEqual({ commands: 1, links: [] });
    // It is the panel the control says it opens.
    expect(
      document
        .getElementById(terminal.getAttribute("aria-controls") ?? "")
        ?.contains(screen.getByText(command)),
    ).toBe(true);

    // The Linux tab shows the same four things, with nothing to open.
    await user.click(screen.getByRole("tab", { name: "Linux" }));
    expect(chosenSystem()).toBe("Linux");
    expect(
      screen.queryByRole("button", { name: IN_FROM_A_TERMINAL }),
    ).toBeNull();
    expect(screen.queryByText(MAC_APP_IS_COMING)).toBeNull();
    expect(whatTheCommandLineShows()).toEqual(opened);

    // The computer to connect is often not the one the chat is open on.
    await user.click(screen.getByRole("tab", { name: "Windows" }));
    expect(chosenSystem()).toBe("Windows");
    const download = await screen.findByRole("link", {
      name: "Download for Windows",
    });
    await waitFor(() =>
      expect(download.getAttribute("href")).toBe(RELEASED_WINDOWS_APP),
    );
    expect(screen.queryByText("Paste this into a terminal:")).toBeNull();
    expect(asked).toHaveBeenCalledTimes(1);

    // Back on macOS the command is folded away again.
    await user.click(screen.getByRole("tab", { name: "macOS" }));
    expect(
      screen
        .getByRole("button", { name: IN_FROM_A_TERMINAL })
        .getAttribute("aria-expanded"),
    ).toBe("false");
    expect(card.querySelector("code")).toBeNull();
  });

  it("opens and folds the Mac's command with the keyboard", async () => {
    const user = userEvent.setup();
    mockMachines([]);
    readOn(MAC);

    render(<ExecutionTargetPicker />);
    await openTheSetupSteps(user);

    const terminal = screen.getByRole("button", {
      name: IN_FROM_A_TERMINAL,
    });
    terminal.focus();
    await user.keyboard("{Enter}");
    expect(terminal.getAttribute("aria-expanded")).toBe("true");
    expect(screen.getByText("Paste this into a terminal:")).toBeDefined();

    await user.keyboard(" ");
    expect(terminal.getAttribute("aria-expanded")).toBe("false");
    expect(screen.queryByText("Paste this into a terminal:")).toBeNull();
  });

  it.each(["Linux", "macOS", "Windows"])(
    "holds the copy button inside the command's box on the %s tab, with nothing beside the box",
    async (system) => {
      const user = userEvent.setup();
      mockMachines([]);
      // Not the hosted AutoGPT, so the Windows tab has a command too.
      servedAt("https://app.example.com", "https://api.example.com/api");
      mockWindowsApp({ state: "available", url: RELEASED_WINDOWS_APP });

      render(<ExecutionTargetPicker />);
      await openTheSetupSteps(user);
      await showTheCommandFor(user, system);

      const tab = screen.getByRole("tabpanel");
      const copy = await within(tab).findByRole("button", {
        name: COPY_COMMAND,
      });
      expect(shows(copy, Copy01Icon)).toBe(true);
      expect(copy.textContent).toBe("");
      // The dark box holds the command and, at its end, the button.
      const box = copy.closest(".bg-surface-inverse-hover");
      expect(Array.from(box?.children ?? [])).toEqual([
        tab.querySelector("pre"),
        copy,
      ]);
      // Beside the box there is only what a screen reader is told.
      const said = whatIsSaidOfTheCopy();
      expect(Array.from(box?.parentElement?.children ?? [])).toEqual([
        box,
        said,
      ]);
      expect(said.classList.contains("sr-only")).toBe(true);
      expect(
        within(tab)
          .getAllByRole("button")
          .map((button) => button.getAttribute("aria-label")),
      ).toEqual(system === "macOS" ? [null, COPY_COMMAND] : [COPY_COMMAND]);
    },
  );

  it.each(["Linux", "macOS"])(
    "copies the whole command on the %s tab, shows a tick, and says so",
    async (system) => {
      const user = userEvent.setup();
      mockMachines([]);
      servedAt("https://app.example.com", "https://api.example.com/api");

      render(<ExecutionTargetPicker />);
      await openTheSetupSteps(user);
      await showTheCommandFor(user, system);

      const said = whatIsSaidOfTheCopy();
      expect(said.textContent).toBe("");
      const copy = screen.getByRole("button", { name: COPY_COMMAND });
      await user.click(copy);

      // All of it, whatever of it the box has room to show.
      expect(await navigator.clipboard.readText()).toBe(
        "curl -fsSL https://app.example.com/install.sh | sh",
      );
      await waitFor(() => expect(shows(copy, Tick02Icon)).toBe(true));
      // The button is the one that was pressed, under the name it had.
      expect(screen.getByRole("button", { name: COPY_COMMAND })).toBe(copy);
      // The same element as before the click, so a screen reader hears it.
      expect(said.isConnected).toBe(true);
      expect(said.textContent).toBe("Command copied.");
    },
  );

  it("copies the line that points the Windows app at this AutoGPT", async () => {
    const user = userEvent.setup();
    mockMachines([]);
    readOn(WINDOWS_PC);
    servedAt("https://app.example.com", "https://api.example.com/api");
    mockWindowsApp({ state: "available", url: RELEASED_WINDOWS_APP });

    render(<ExecutionTargetPicker />);
    await openTheSetupSteps(user);
    const copy = await screen.findByRole("button", { name: COPY_COMMAND });
    await user.click(copy);

    expect(await navigator.clipboard.readText()).toBe(
      windowsSettingsLine(
        "https://api.example.com",
        "https://app.example.com/auth",
      ),
    );
    await waitFor(() => expect(shows(copy, Tick02Icon)).toBe(true));
  });

  it("shows the tick for two seconds after a copy, then the copy icon again", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    const user = userEvent.setup({ advanceTimers: vi.advanceTimersByTime });
    mockMachines([]);

    try {
      render(<ExecutionTargetPicker />);
      await openTheSetupSteps(user);
      const said = whatIsSaidOfTheCopy();
      const copy = screen.getByRole("button", { name: COPY_COMMAND });

      // From the press on, only the test moves the clock: the two seconds
      // are counted from the copy, however long the card takes to show it.
      // A press through user-event would wait on a timer that never comes.
      vi.setTimerTickMode("manual");
      fireEvent.click(copy);
      await act(() => vi.advanceTimersByTimeAsync(0));
      expect(shows(copy, Tick02Icon)).toBe(true);
      await act(() => vi.advanceTimersByTimeAsync(1_999));
      expect(shows(copy, Tick02Icon)).toBe(true);
      await act(() => vi.advanceTimersByTimeAsync(1));

      expect(shows(copy, Copy01Icon)).toBe(true);
      expect(said.textContent).toBe("");

      // A second copy is said again.
      fireEvent.click(copy);
      await act(() => vi.advanceTimersByTimeAsync(0));
      expect(shows(copy, Tick02Icon)).toBe(true);
      expect(said.textContent).toBe("Command copied.");
    } finally {
      vi.useRealTimers();
    }
  });

  it("counts the two seconds from the last press, when the button is pressed again", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    const user = userEvent.setup({ advanceTimers: vi.advanceTimersByTime });
    mockMachines([]);

    try {
      render(<ExecutionTargetPicker />);
      await openTheSetupSteps(user);
      const copy = screen.getByRole("button", { name: COPY_COMMAND });

      // Only the test moves the clock from the first press on.
      vi.setTimerTickMode("manual");
      fireEvent.click(copy);
      await act(() => vi.advanceTimersByTimeAsync(1_500));
      fireEvent.click(copy);
      await act(() => vi.advanceTimersByTimeAsync(0));

      // 3.4 s after the first press, 1.9 s after the second.
      await act(() => vi.advanceTimersByTimeAsync(1_900));
      expect(shows(copy, Tick02Icon)).toBe(true);
      await act(() => vi.advanceTimersByTimeAsync(100));
      expect(shows(copy, Copy01Icon)).toBe(true);
    } finally {
      vi.useRealTimers();
    }
  });

  it("says so where a person can see it when the command can't be copied", async () => {
    const user = userEvent.setup();
    mockMachines([]);

    render(<ExecutionTargetPicker />);
    await openTheSetupSteps(user);
    const said = whatIsSaidOfTheCopy();
    expect(said.classList.contains("sr-only")).toBe(true);
    vi.spyOn(navigator.clipboard, "writeText").mockRejectedValue(
      new DOMException("Write permission denied.", "NotAllowedError"),
    );
    const copy = screen.getByRole("button", { name: COPY_COMMAND });
    await user.click(copy);

    await waitFor(() =>
      expect(said.textContent).toBe(
        "Could not copy the command. Select it and copy it by hand.",
      ),
    );
    expect(said.classList.contains("sr-only")).toBe(false);
    // No tick claims a copy that did not happen.
    expect(shows(copy, Copy01Icon)).toBe(true);
  });

  it("moves between the kinds of computer with the keyboard", async () => {
    const user = userEvent.setup();
    mockMachines([]);
    readOn(MAC);
    mockWindowsApp({ state: "not-yet" });

    render(<ExecutionTargetPicker />);
    await openTheSetupSteps(user);

    const tabs = screen.getByRole("tablist", { name: "Kind of computer" });
    expect(
      within(tabs)
        .getAllByRole("tab")
        .map((tab) => tab.textContent),
    ).toEqual(["Windows", "macOS", "Linux"]);
    screen.getByRole("tab", { name: "macOS" }).focus();
    await user.keyboard("{ArrowLeft}");

    expect(chosenSystem()).toBe("Windows");
    await waitFor(() => expect(whatTheTabSays()).toBe(NO_WINDOWS_APP_YET));
  });

  it.each([
    [
      "the hosted AutoGPT",
      "https://platform.agpt.co",
      "https://backend.agpt.co/api",
    ],
    [
      "a self-hosted AutoGPT",
      "https://app.example.com",
      "https://api.example.com/api",
    ],
    ["this computer", "http://localhost:3000", "http://localhost:8006/api"],
  ])(
    "holds one thing to do for each kind of computer on %s, and none of the steps that came after it",
    async (_case, origin, apiURL) => {
      const user = userEvent.setup();
      mockMachines([]);
      servedAt(origin, apiURL);
      mockWindowsApp({ state: "available", url: RELEASED_WINDOWS_APP });

      render(<ExecutionTargetPicker />);
      await openTheSetupSteps(user);

      for (const system of ["Linux", "macOS", "Windows"]) {
        await showTheCommandFor(user, system);
        if (system === "Windows") {
          await screen.findByRole("link", { name: "Download for Windows" });
        }

        const card = screen.getByRole("region", {
          name: "Connect a Computer",
        });
        expect(card.textContent).not.toMatch(
          /autogpt-shim|Keep the computer connected|Start automatically|pipx|Local PC executor|Sign in to this|install\.ps1/,
        );
        expect(wordsOfTheCard()).not.toMatch(/config\.toml/);
        expect(card.querySelector("details")).toBeNull();
        // The script at the address's root is the deployment's own and
        // connects to it, so no command names a word or an address for it.
        for (const command of Array.from(card.querySelectorAll("code"))) {
          expect(command.textContent).not.toMatch(
            /\bconnect\b|--proto|--tlsv1|local-pc|sh -s|--platform-/,
          );
        }
      }
    },
  );

  it("shows the setup card as waiting, with nothing on it that looks like success", async () => {
    const user = userEvent.setup();
    mockMachines([]);

    render(<ExecutionTargetPicker />);
    await openTheSetupSteps(user);

    const waiting = await screen.findByText(
      "Waiting for a signed-in computer…",
    );
    const card = screen.getByRole("region", { name: "Connect a Computer" });
    expect(inASuccessColour(card)).toEqual([]);
    expect(
      waiting.querySelector('[data-slot="loading-spinner"]'),
    ).not.toBeNull();
  });

  it("invalidates the folder when a paginated response changes its binding", async () => {
    const user = userEvent.setup();
    mockMachines();
    server.use(
      http.post(DIRECTORIES_URL, async ({ request }) => {
        const body = (await request.json()) as Record<string, unknown>;
        const home = {
          directory_ref: "home-ref",
          name: "Home",
          path: "C:\\Users\\Ada",
        };
        return HttpResponse.json({
          connection_id: "connection-1",
          browse_id: body.cursor ? "unexpected-browse" : "browse-1",
          current: body.directory_ref ? home : null,
          parent_ref: null,
          entries: body.directory_ref
            ? [{ ...home, directory_ref: "child-ref", name: "Child" }]
            : [home],
          next_cursor: body.directory_ref ? "next-page" : null,
          truncated: false,
          expires_at: 1,
        });
      }),
    );

    render(<ExecutionTargetPicker />);
    await chooseLocalPC(user);
    await user.click(await screen.findByRole("button", { name: "Home" }));
    await user.click(
      await screen.findByRole("button", { name: "Load More Folders" }),
    );

    await screen.findAllByText(/folders on this computer changed/i);
    expect(
      (
        screen.getByRole("button", {
          name: "Use This Folder",
        }) as HTMLButtonElement
      ).disabled,
    ).toBe(true);
    expect(screen.queryByText("C:\\Users\\Ada")).toBeNull();
  });

  it("invalidates the folder when opening one returns a different folder", async () => {
    const user = userEvent.setup();
    mockMachines();
    server.use(
      http.post(DIRECTORIES_URL, async ({ request }) => {
        const body = (await request.json()) as Record<string, unknown>;
        const home = {
          directory_ref: "home-ref",
          name: "Home",
          path: "C:\\Users\\Ada",
        };
        const other = {
          directory_ref: "other-ref",
          name: "Other",
          path: "C:\\Users\\Other",
        };
        return HttpResponse.json({
          connection_id: "connection-1",
          browse_id: "browse-1",
          current: body.directory_ref ? other : null,
          parent_ref: null,
          entries: body.directory_ref ? [] : [home],
          next_cursor: null,
          truncated: false,
          expires_at: 1,
        });
      }),
    );

    render(<ExecutionTargetPicker />);
    await chooseLocalPC(user);
    await user.click(await screen.findByRole("button", { name: "Home" }));

    await screen.findAllByText(/folders on this computer changed/i);
    expect(
      (
        screen.getByRole("button", {
          name: "Use This Folder",
        }) as HTMLButtonElement
      ).disabled,
    ).toBe(true);
    expect(screen.queryByText("C:\\Users\\Other")).toBeNull();
  });

  it("preserves a selected folder while the first machine check is pending", async () => {
    const selectedTarget = {
      kind: "local" as const,
      machineID: "machine-1",
      machineLabel: "Workstation",
      connectionID: "connection-1",
      browseID: "browse-1",
      directoryRef: "folder-1",
      displayPath: "C:\\Projects",
    };
    // The computers are checked only while the folder dialog is open.
    useCopilotUIStore.setState({
      newChatExecutionTarget: selectedTarget,
      isExecutionTargetPickerOpen: true,
    });
    const checkStarted = vi.fn();
    const heldChecks: Array<() => void> = [];
    let checksReleased = false;
    server.use(
      http.get(EXECUTORS_URL, async () => {
        checkStarted();
        if (!checksReleased) {
          await new Promise<void>((resolve) => heldChecks.push(resolve));
        }
        return HttpResponse.json({ executors: [MACHINE] });
      }),
      http.post(DIRECTORIES_URL, () =>
        HttpResponse.json({
          connection_id: "connection-1",
          browse_id: "browse-1",
          current: null,
          parent_ref: null,
          entries: [],
          truncated: false,
          expires_at: "2026-07-10T18:00:00Z",
        }),
      ),
    );

    render(<ExecutionTargetPicker />);

    try {
      await waitFor(() => expect(checkStarted).toHaveBeenCalled());
      expect(
        await screen.findByText("Looking for connected computers…"),
      ).toBeDefined();
      expect(useCopilotUIStore.getState().newChatExecutionTarget).toEqual(
        selectedTarget,
      );
    } finally {
      // Frees every held check; the 3 s polls after this answer at once.
      checksReleased = true;
      heldChecks.splice(0).forEach((release) => release());
    }

    // The folders load once the computers have, so the check is over.
    expect(
      await screen.findByText("This folder has no subfolders."),
    ).toBeDefined();
    expect(useCopilotUIStore.getState().newChatExecutionTarget).toEqual(
      selectedTarget,
    );
  });

  it("surfaces stale directory failures and offers retry", async () => {
    const user = userEvent.setup();
    mockMachines();
    const requests: unknown[] = [];
    server.use(
      http.post(DIRECTORIES_URL, async ({ request }) => {
        requests.push(await request.json());
        return HttpResponse.json(
          { detail: "Executor connection changed" },
          { status: 409 },
        );
      }),
    );

    render(<ExecutionTargetPicker />);
    await chooseLocalPC(user);

    expect(
      await screen.findAllByText(/computer or folder changed/i),
    ).not.toHaveLength(0);
    expect(screen.getByRole("button", { name: "Retry" })).toBeDefined();
    expect(useCopilotUIStore.getState().executionTargetError).toMatch(
      /changed/i,
    );
    await user.click(screen.getByRole("button", { name: "Retry" }));
    await waitFor(() => expect(requests).toHaveLength(2));
    expect(requests).toEqual([
      {
        expected_connection_id: "connection-1",
        browse_id: null,
        directory_ref: null,
      },
      {
        expected_connection_id: "connection-1",
        browse_id: null,
        directory_ref: null,
      },
    ]);
  });

  it("clears a previously confirmed folder after a stale browse response", async () => {
    const user = userEvent.setup();
    mockMachines();
    let stale = false;
    server.use(
      http.post(DIRECTORIES_URL, () =>
        stale
          ? HttpResponse.json({ detail: "Browse expired" }, { status: 409 })
          : HttpResponse.json({
              connection_id: "connection-1",
              browse_id: "browse-1",
              current: {
                directory_ref: "home-ref",
                name: "Home",
                path: "C:\\Users\\Ada",
              },
              parent_ref: null,
              entries: [],
              truncated: false,
              expires_at: 1,
            }),
      ),
    );
    render(<ExecutionTargetPicker />);
    await chooseLocalPC(user);
    await waitFor(() => {
      expect(
        screen.getByRole("button", { name: "Use This Folder" }),
      ).toHaveProperty("disabled", false);
    });
    await user.click(screen.getByRole("button", { name: "Use This Folder" }));
    stale = true;
    await user.click(screen.getByRole("button", { name: /^Folder: / }));

    await screen.findAllByText(/computer or folder changed/i);
    expect(useCopilotUIStore.getState().newChatExecutionTarget).toMatchObject({
      kind: "local",
      machineID: "machine-1",
      connectionID: "connection-1",
      browseID: null,
      directoryRef: null,
      displayPath: null,
    });
  });

  it("keeps the chosen computer, without its folder, when it goes offline", async () => {
    const other = {
      ...MACHINE,
      machine_id: "machine-2",
      connection_id: "connection-2",
      display_name: "Laptop",
    };
    useCopilotUIStore.setState({
      newChatExecutionTarget: {
        kind: "local",
        machineID: "machine-1",
        machineLabel: "Workstation",
        connectionID: "connection-1",
        browseID: "browse-1",
        directoryRef: "folder-1",
        displayPath: "C:\\Projects",
      },
      isExecutionTargetPickerOpen: true,
    });
    mockMachines([other]);

    render(<ExecutionTargetPicker />);

    // Not moved to the computer that is still there: nobody chose it.
    await waitFor(() => {
      expect(useCopilotUIStore.getState().newChatExecutionTarget).toEqual({
        kind: "local",
        machineID: "machine-1",
        machineLabel: "Workstation",
        connectionID: null,
        browseID: null,
        directoryRef: null,
        displayPath: null,
      });
    });
    expect(
      await screen.findByText(
        "Workstation is offline. Reconnect it, or choose another computer under Run on.",
      ),
    ).toBeDefined();
    expect(
      screen.getByRole("dialog", { name: "Choose a Folder on Workstation" }),
    ).toBeDefined();
    expect(
      screen.queryByRole("button", { name: "Use This Folder" }),
    ).toBeNull();
    expect(
      // Behind the dialog, which hides the page from the accessibility tree.
      screen.getByRole("button", {
        name: "Run on: Workstation (offline)",
        hidden: true,
      }),
    ).toBeDefined();
  });
});

// The colour roles are the design system's vocabulary: a success role on an
// element is what makes it look like success.
function inASuccessColour(root: HTMLElement) {
  return Array.from(root.querySelectorAll("*")).filter((element) =>
    /\bsuccess\b/.test(element.getAttribute("class") ?? ""),
  );
}

// The line that points the Windows app at a deployment, as the card gives
// it: the same for every deployment but for its two addresses.
function windowsSettingsLine(backend: string, signInPages: string) {
  return String.raw`& { $ErrorActionPreference = 'Stop'; $folder = "$env:APPDATA\autogpt-local-executor"; $file = "$folder\config.toml"; $rest = @(if (Test-Path -LiteralPath $file) { [IO.File]::ReadAllLines($file) | Where-Object { $_ -notmatch '^\s*["\x27]?platform_(ws_|oauth_)?url["\x27]?\s*=' } }); New-Item -ItemType Directory -Force $folder | Out-Null; [IO.File]::WriteAllLines("$file.new", [string[]](@('platform_url = "${backend}"', 'platform_oauth_url = "${signInPages}"') + $rest)); Move-Item -Force -LiteralPath "$file.new" -Destination $file }`;
}

function readOn(userAgent: string) {
  vi.spyOn(window.navigator, "userAgent", "get").mockReturnValue(userAgent);
}

function servedAt(origin: string, apiURL: string) {
  vi.spyOn(window.location, "origin", "get").mockReturnValue(origin);
  vi.spyOn(environment, "getAGPTServerApiUrl").mockReturnValue(apiURL);
}

function mockWindowsApp(answer: WindowsApp) {
  const asked = vi.fn();
  server.use(
    http.get(WINDOWS_APP_URL, () => {
      asked();
      return HttpResponse.json(answer);
    }),
  );
  return asked;
}

// The cache has the answer before the card has heard it: React Query tells
// its observers in a later flush.
async function theCardHasHeardAboutTheWindowsApp(queryClient: QueryClient) {
  await waitFor(() =>
    expect(
      queryClient.getQueryState(["local-pc", "windows-app"])?.status,
    ).not.toBe("pending"),
  );
  await act(
    () => new Promise<void>((resolve) => notifyManager.schedule(resolve)),
  );
}

// Picks the tab, and on macOS opens the command, which is folded away there.
async function showTheCommandFor(
  user: ReturnType<typeof userEvent.setup>,
  system: string,
) {
  await user.click(screen.getByRole("tab", { name: system }));
  if (system !== "macOS") return;
  await user.click(screen.getByRole("button", { name: IN_FROM_A_TERMINAL }));
}

// Whether a button shows this icon, by the strokes the icon is drawn with.
function shows(button: HTMLElement, icon: IconSvgElement) {
  const strokes = Array.from(button.querySelectorAll("svg path")).map(
    (stroke) => stroke.getAttribute("d"),
  );
  return (
    strokes.length > 0 &&
    strokes.join(" ") === icon.map(([, drawn]) => drawn.d).join(" ")
  );
}

// Where the card says a copy was made, or could not be. The dialog has a
// status of its own, for a computer that connects.
function whatIsSaidOfTheCopy() {
  return within(screen.getByRole("tabpanel")).getByRole("status");
}

// The four things the Linux tab shows, and the macOS tab once opened.
function whatTheCommandLineShows() {
  const tab = screen.getByRole("tabpanel");
  const command = tab.querySelector("code");
  const block = command?.closest("pre")?.parentElement?.parentElement;
  return {
    label: block?.previousElementSibling?.textContent,
    command: command?.textContent,
    copy: block
      ? within(block).getByRole("button").getAttribute("aria-label")
      : undefined,
    does: block?.nextElementSibling?.textContent,
  };
}

function chosenSystem() {
  return screen.getByRole("tab", { selected: true }).textContent;
}

// The chosen tab's words as a person meets them: without what is laid out
// only to hold a place, which nobody sees or hears.
function whatTheTabSays() {
  const tab = screen.getByRole("tabpanel").cloneNode(true) as HTMLElement;
  for (const unseen of Array.from(
    tab.querySelectorAll('[aria-hidden="true"]'),
  )) {
    unseen.remove();
  }
  return tab.textContent;
}

// What the chosen tab gives a person to do: commands to run and links to follow.
function actionsOnTheTab() {
  const tab = screen.getByRole("tabpanel");
  return {
    commands: tab.querySelectorAll("code").length,
    links: within(tab)
      .queryAllByRole("link")
      .map((link) => link.textContent),
  };
}

// The card's words without the line that points the Windows app at a
// deployment, which names the settings file it writes.
function wordsOfTheCard() {
  const card = screen
    .getByRole("region", { name: "Connect a Computer" })
    .cloneNode(true) as HTMLElement;
  for (const title of Array.from(card.querySelectorAll("p"))) {
    if (title.textContent === "Point the app at this AutoGPT") {
      title.parentElement?.remove();
    }
  }
  return card.textContent ?? "";
}

async function chooseLocalPC(user: ReturnType<typeof userEvent.setup>) {
  await user.click(screen.getByRole("button", { name: "Run on: Cloud" }));
  await user.click(
    await screen.findByRole("menuitemradio", { name: "Workstation, Windows" }),
  );
  await screen.findByRole("dialog", { name: "Choose a Folder on Workstation" });
}

async function openTheSetupSteps(user: ReturnType<typeof userEvent.setup>) {
  await user.click(screen.getByRole("button", { name: "Run on: Cloud" }));
  await user.click(
    await screen.findByRole("menuitem", { name: "Connect a computer" }),
  );
  await screen.findByRole("dialog", { name: "Run Chats on a Computer" });
}
