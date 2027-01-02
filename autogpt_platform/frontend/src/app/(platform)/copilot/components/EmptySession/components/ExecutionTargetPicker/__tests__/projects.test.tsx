import { useCopilotUIStore } from "@/app/(platform)/copilot/store";
import { getGetFeatureFlagsMockHandler } from "@/app/api/__generated__/endpoints/feature-flags/feature-flags.msw";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import { server } from "@/mocks/mock-server";
import { Flag } from "@/services/feature-flags/use-get-flag";
import { Key, storage } from "@/services/storage/local-storage";
import { render, screen } from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { ExecutionTargetPicker } from "../ExecutionTargetPicker";

const EXECUTORS_URL = "http://localhost:3000/api/proxy/api/copilot/executors";
const PROJECTS_URL =
  "http://localhost:3000/api/proxy/api/copilot/local-projects";

const MACHINE = {
  machine_id: "machine-1",
  connection_id: "connection-1",
  display_name: "Workstation",
  platform: "darwin",
  arch: "arm64",
  shim_version: "0.2.0",
  capabilities: ["files", "shell"],
};

vi.mock("@/lib/auth/hooks/useAuth", () => ({
  useAuth: () => ({ user: { id: "user-1" } }),
}));

function project(id: string, name: string, machineID = "machine-1") {
  return {
    id,
    name,
    machine_id: machineID,
    folders: [{ path: "/work/app" }, { path: "/work/docs" }],
    environments: [],
    created_at: "2026-12-19T10:00:00Z",
    updated_at: "2026-12-19T10:00:00Z",
  };
}

function startOnMachine() {
  useCopilotUIStore.setState({
    newChatExecutionTarget: {
      kind: "local",
      machineID: "machine-1",
      machineLabel: "Workstation",
      connectionID: "connection-1",
      browseID: null,
      directoryRef: null,
      displayPath: null,
    },
    isExecutionTargetPickerOpen: false,
    executionTargetError: null,
  });
}

describe("ExecutionTargetPicker with saved projects", () => {
  beforeEach(() => {
    storage.set(Key.COPILOT_LOCAL_PC_WARNING_ACKED, "user-1");
    // The flags are asked for once the session has loaded.
    useAuthStore.setState({ user: null, isUserLoading: false });
    server.use(
      getGetFeatureFlagsMockHandler({
        flags: { [Flag.LOCAL_PC_PROJECTS]: true },
        configured: true,
      }),
      http.get(EXECUTORS_URL, () =>
        HttpResponse.json({ executors: [MACHINE] }),
      ),
      http.get(PROJECTS_URL, () =>
        HttpResponse.json([
          project("p1", "Storefront"),
          project("p2", "Elsewhere", "machine-2"),
        ]),
      ),
    );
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

  it("offers no projects with projects off", async () => {
    server.use(
      getGetFeatureFlagsMockHandler({
        flags: { [Flag.LOCAL_PC_PROJECTS]: false },
        configured: true,
      }),
    );
    startOnMachine();
    render(<ExecutionTargetPicker />);

    expect(
      await screen.findByRole("button", { name: "Choose folder" }),
    ).toBeDefined();
    expect(screen.queryByRole("button", { name: "Use a project" })).toBeNull();
  });

  it("picks a project without choosing any folder", async () => {
    const user = userEvent.setup();
    startOnMachine();
    render(<ExecutionTargetPicker />);

    await user.click(
      await screen.findByRole("button", { name: "Use a project" }),
    );
    await user.click(
      await screen.findByRole("menuitemradio", { name: /^Storefront/ }),
    );

    expect(useCopilotUIStore.getState().newChatExecutionTarget).toMatchObject({
      machineID: "machine-1",
      projectID: "p1",
      projectName: "Storefront",
      directoryRef: null,
    });
    expect(
      await screen.findByRole("button", {
        name: "Project: Storefront. Change project",
      }),
    ).toBeDefined();
    expect(screen.queryByRole("button", { name: "Choose folder" })).toBeNull();
  });

  it("lists only the projects on the chosen computer", async () => {
    const user = userEvent.setup();
    startOnMachine();
    render(<ExecutionTargetPicker />);

    await user.click(
      await screen.findByRole("button", { name: "Use a project" }),
    );

    expect(
      await screen.findByRole("menuitemradio", { name: /^Storefront/ }),
    ).toBeDefined();
    expect(
      screen.queryByRole("menuitemradio", { name: /^Elsewhere/ }),
    ).toBeNull();
  });

  it("goes back to picking folders by hand", async () => {
    const user = userEvent.setup();
    startOnMachine();
    useCopilotUIStore.setState((state) => ({
      newChatExecutionTarget: {
        ...state.newChatExecutionTarget,
        projectID: "p1",
        projectName: "Storefront",
      } as typeof state.newChatExecutionTarget,
    }));
    render(<ExecutionTargetPicker />);

    await user.click(
      screen.getByRole("button", {
        name: "Project: Storefront. Change project",
      }),
    );
    await user.click(
      await screen.findByRole("menuitemradio", {
        name: /^Pick folders myself/,
      }),
    );

    expect(useCopilotUIStore.getState().newChatExecutionTarget).toMatchObject({
      projectID: null,
      projectName: null,
    });
    expect(
      await screen.findByRole("button", { name: "Choose folder" }),
    ).toBeDefined();
  });

  it("lets the keyboard retry a failed project lookup", async () => {
    const user = userEvent.setup();
    let attempts = 0;
    server.use(
      http.get(PROJECTS_URL, () => {
        attempts += 1;
        if (attempts === 1) return HttpResponse.error();
        return HttpResponse.json([project("p1", "Storefront")]);
      }),
    );
    startOnMachine();
    render(<ExecutionTargetPicker />);

    await user.click(
      await screen.findByRole("button", { name: "Use a project" }),
    );
    const retry = await screen.findByRole("menuitem", { name: "Retry" });
    retry.focus();
    await user.keyboard("{Enter}");

    expect(
      await screen.findByRole("menuitemradio", { name: /^Storefront/ }),
    ).toBeDefined();
  });
});
