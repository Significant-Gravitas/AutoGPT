import { useCopilotUIStore } from "@/app/(platform)/copilot/store";
import { server } from "@/mocks/mock-server";
import { Key, storage } from "@/services/storage/local-storage";
import { act, render, screen, waitFor } from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { ExecutionTargetPicker } from "../ExecutionTargetPicker";

const EXECUTORS_URL = "http://localhost:3000/api/proxy/api/copilot/executors";
const DIRECTORIES_URL =
  "http://localhost:3000/api/proxy/api/copilot/executors/machine-1/directories";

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

const FIRST = {
  kind: "local" as const,
  machineID: "machine-1",
  machineLabel: "Workstation",
  connectionID: "connection-1",
  browseID: "browse-1",
  directoryRef: "app-ref",
  displayPath: "C:\\Work\\app",
};

function startOn(target: Record<string, unknown>) {
  useCopilotUIStore.setState({
    newChatExecutionTarget: { ...FIRST, ...target },
    isExecutionTargetPickerOpen: false,
    executionTargetError: null,
  });
}

// A folder the person browses to, in a browse of its own.
function browseTo(path: string, ref: string, browseID: string) {
  server.use(
    http.get(EXECUTORS_URL, () => HttpResponse.json({ executors: [MACHINE] })),
    http.post(DIRECTORIES_URL, () =>
      HttpResponse.json({
        connection_id: "connection-1",
        browse_id: browseID,
        current: { directory_ref: ref, name: path.split("\\").at(-1), path },
        parent_ref: null,
        entries: [],
        truncated: false,
        expires_at: "2026-07-10T18:00:00Z",
      }),
    ),
  );
}

describe("ExecutionTargetPicker with several folders", () => {
  beforeEach(() => {
    storage.set(Key.COPILOT_LOCAL_PC_WARNING_ACKED, "user-1");
  });

  afterEach(() => {
    storage.clean(Key.COPILOT_LOCAL_PC_WARNING_ACKED);
    useCopilotUIStore.setState({
      newChatExecutionTarget: { kind: "cloud" },
      isExecutionTargetPickerOpen: false,
      executionTargetError: null,
    });
    vi.restoreAllMocks();
  });

  it("adds a second folder, picked in its own browse", async () => {
    const user = userEvent.setup();
    startOn({});
    browseTo("C:\\Work\\docs", "docs-ref", "browse-2");
    render(<ExecutionTargetPicker />);

    await user.click(
      screen.getByRole("button", { name: "Add another folder" }),
    );
    await screen.findByRole("dialog", {
      name: "Choose a Folder on Workstation",
    });
    await user.click(
      await screen.findByRole("button", { name: "Use This Folder" }),
    );

    expect(useCopilotUIStore.getState().newChatExecutionTarget).toMatchObject({
      directoryRef: "app-ref",
      extraFolders: [
        {
          browseID: "browse-2",
          directoryRef: "docs-ref",
          displayPath: "C:\\Work\\docs",
        },
      ],
    });
    expect(
      await screen.findByRole("button", {
        name: "Remove folder C:\\Work\\docs",
      }),
    ).toBeDefined();
  });

  it("keeps the first folder when another is removed", async () => {
    const user = userEvent.setup();
    startOn({
      extraFolders: [
        {
          browseID: "b2",
          directoryRef: "docs-ref",
          displayPath: "C:\\Work\\docs",
        },
      ],
    });
    browseTo("C:\\Work\\docs", "docs-ref", "b2");
    render(<ExecutionTargetPicker />);

    await user.click(
      screen.getByRole("button", { name: "Remove folder C:\\Work\\docs" }),
    );

    expect(useCopilotUIStore.getState().newChatExecutionTarget).toMatchObject({
      directoryRef: "app-ref",
      extraFolders: [],
    });
  });

  it("refuses the same folder twice", async () => {
    const user = userEvent.setup();
    startOn({});
    browseTo("C:\\Work\\app", "app-ref-again", "browse-2");
    render(<ExecutionTargetPicker />);

    await user.click(
      screen.getByRole("button", { name: "Add another folder" }),
    );
    await user.click(
      await screen.findByRole("button", { name: "Use This Folder" }),
    );

    const target = useCopilotUIStore.getState().newChatExecutionTarget;
    expect(target.kind === "local" ? (target.extraFolders ?? []) : []).toEqual(
      [],
    );
    expect(await screen.findByText(/already part of this chat/)).toBeDefined();
  });

  it("stops offering more folders at four", () => {
    const extra = (n: number) => ({
      browseID: `b${n}`,
      directoryRef: `r${n}`,
      displayPath: `C:\\Work\\f${n}`,
    });
    startOn({ extraFolders: [extra(1), extra(2), extra(3)] });
    browseTo("C:\\Work\\x", "x", "bx");
    render(<ExecutionTargetPicker />);

    expect(
      screen.queryByRole("button", { name: "Add another folder" }),
    ).toBeNull();
  });

  it("does not offer another folder before the first is chosen", () => {
    startOn({ browseID: null, directoryRef: null, displayPath: null });
    browseTo("C:\\Work\\x", "x", "bx");
    render(<ExecutionTargetPicker />);

    expect(
      screen.queryByRole("button", { name: "Add another folder" }),
    ).toBeNull();
  });

  it("leaves add mode when the chosen folder goes stale and comes back", async () => {
    const user = userEvent.setup();
    startOn({});
    browseTo("C:\\Work\\docs", "docs-ref", "browse-2");
    render(<ExecutionTargetPicker />);

    await user.click(
      screen.getByRole("button", { name: "Add another folder" }),
    );
    await screen.findByRole("dialog", {
      name: "Choose a Folder on Workstation",
    });

    act(() => {
      useCopilotUIStore.getState().setNewChatExecutionTarget({
        ...FIRST,
        browseID: null,
        directoryRef: null,
        displayPath: null,
      });
    });
    act(() => {
      useCopilotUIStore.getState().setNewChatExecutionTarget({ ...FIRST });
    });

    const useFolder = await screen.findByRole("button", {
      name: "Use This Folder",
    });
    await waitFor(() =>
      expect((useFolder as HTMLButtonElement).disabled).toBe(false),
    );
    await user.click(useFolder);
    await waitFor(() =>
      expect(useCopilotUIStore.getState().newChatExecutionTarget).toMatchObject(
        {
          directoryRef: "docs-ref",
        },
      ),
    );

    const target = useCopilotUIStore.getState().newChatExecutionTarget;
    expect(target.kind === "local" ? (target.extraFolders ?? []) : []).toEqual(
      [],
    );
  });
});
