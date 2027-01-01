import { getGetFeatureFlagsMockHandler } from "@/app/api/__generated__/endpoints/feature-flags/feature-flags.msw";
import type { LocalProject } from "@/app/api/__generated__/models/localProject";
import type { LocalProjectInput } from "@/app/api/__generated__/models/localProjectInput";
import { Toaster } from "@/components/molecules/Toast/toaster";
import { server } from "@/mocks/mock-server";
import { Flag } from "@/services/feature-flags/use-get-flag";
import { render, screen } from "@/tests/integrations/test-utils";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { Component, type ReactNode } from "react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import SettingsProjectsPage from "../page";

const EXECUTORS_URL = "http://localhost:3000/api/proxy/api/copilot/executors";
const PROJECTS_URL =
  "http://localhost:3000/api/proxy/api/copilot/local-projects";
const PROJECT_URL = `${PROJECTS_URL}/:projectId`;

const MACHINE = {
  machine_id: "machine-1",
  connection_id: "connection-1",
  display_name: "Workstation",
  platform: "darwin",
  arch: "arm64",
  shim_version: "0.2.0",
  capabilities: ["files", "shell"],
};

let saved: LocalProject[] = [];
let sent: LocalProjectInput[] = [];

function project(id: string, input: LocalProjectInput): LocalProject {
  return {
    ...input,
    id,
    created_at: "2026-12-19T10:00:00Z",
    updated_at: "2026-12-19T10:00:00Z",
  } as unknown as LocalProject;
}

function storefront() {
  return project("p1", {
    name: "Storefront",
    machine_id: "machine-1",
    folders: [{ path: "/work/app" }],
    environments: [
      { label: "venv", kind: "python_venv", path: "/work/app/.venv" },
    ],
  });
}

async function readInput(request: Request) {
  const input = (await request.json()) as LocalProjectInput;
  sent.push(input);
  return input;
}

class ShowsThrownError extends Component<
  { children: ReactNode },
  { message: string | null }
> {
  state = { message: null };

  static getDerivedStateFromError(error: Error) {
    return { message: error.message };
  }

  render() {
    return this.state.message ?? this.props.children;
  }
}

describe("Settings > Projects", () => {
  beforeEach(() => {
    saved = [];
    sent = [];
    server.use(
      getGetFeatureFlagsMockHandler({
        flags: {
          [Flag.LOCAL_PC_EXECUTOR]: true,
          [Flag.LOCAL_PC_PROJECTS]: true,
        },
        configured: true,
      }),
      http.get(EXECUTORS_URL, () =>
        HttpResponse.json({ executors: [MACHINE] }),
      ),
      http.get(PROJECTS_URL, () => HttpResponse.json(saved)),
      http.post(PROJECTS_URL, async ({ request }) => {
        const created = project("p-new", await readInput(request));
        saved = [...saved, created];
        return HttpResponse.json(created, { status: 201 });
      }),
      http.put(PROJECT_URL, async ({ request }) => {
        const changed = project("p1", await readInput(request));
        saved = [changed];
        return HttpResponse.json(changed);
      }),
      http.delete(PROJECT_URL, () => {
        saved = [];
        return new HttpResponse(null, { status: 204 });
      }),
    );
  });

  it("is not found with projects off", async () => {
    server.use(
      getGetFeatureFlagsMockHandler({
        flags: {
          [Flag.LOCAL_PC_EXECUTOR]: true,
          [Flag.LOCAL_PC_PROJECTS]: false,
        },
        configured: true,
      }),
    );
    vi.spyOn(console, "error").mockImplementation(() => {});
    render(
      <ShowsThrownError>
        <SettingsProjectsPage />
      </ShowsThrownError>,
    );

    expect(
      await screen.findByText("NEXT_HTTP_ERROR_FALLBACK;404"),
    ).toBeDefined();
  });

  it("saves a new project with its folders and an environment", async () => {
    const user = userEvent.setup();
    render(<SettingsProjectsPage />);

    expect(await screen.findByText("No projects yet.")).toBeDefined();
    const start = screen.getByRole("button", { name: "New project" });
    await expect.poll(() => start.hasAttribute("disabled")).toBe(false);
    await user.click(start);

    await user.click(screen.getByRole("button", { name: "Save project" }));
    expect(await screen.findByText("Give the project a name.")).toBeDefined();

    await user.type(screen.getByLabelText("Name"), "Shop");
    await user.type(
      screen.getByLabelText("Folders"),
      "/work/web{Enter}/work/api",
    );
    await user.click(
      screen.getByRole("button", { name: "Add an environment" }),
    );
    await user.type(screen.getByLabelText("Label"), "pnpm");
    await user.type(screen.getByLabelText("Path"), "/work/web");
    await user.type(screen.getByLabelText("Command"), "pnpm i");
    await user.type(screen.getByLabelText("Note"), "node 24");
    await user.click(screen.getByRole("button", { name: "Save project" }));

    expect(
      await screen.findByText(/Workstation.*2 folders · 1 environment/),
    ).toBeDefined();
    expect(sent[0]).toMatchObject({
      name: "Shop",
      machine_id: "machine-1",
      folders: [{ path: "/work/web" }, { path: "/work/api" }],
      environments: [
        {
          label: "pnpm",
          path: "/work/web",
          command: "pnpm i",
          note: "node 24",
          folder: null,
        },
      ],
    });
  });

  it("changes a project and can drop an environment from it", async () => {
    const user = userEvent.setup();
    saved = [storefront()];
    render(<SettingsProjectsPage />);

    await user.click(
      await screen.findByRole("button", { name: "Edit Storefront" }),
    );
    await user.clear(screen.getByLabelText("Name"));
    await user.type(screen.getByLabelText("Name"), "Shopfront");
    await user.click(
      screen.getByRole("button", { name: "Remove environment venv" }),
    );
    await user.click(screen.getByRole("button", { name: "Save project" }));

    expect(await screen.findByText("Shopfront")).toBeDefined();
    expect(sent[0]).toMatchObject({ name: "Shopfront", environments: [] });
  });

  it("deletes a project only after a second click", async () => {
    const user = userEvent.setup();
    saved = [storefront()];
    render(<SettingsProjectsPage />);

    await user.click(
      await screen.findByRole("button", { name: "Delete Storefront" }),
    );
    expect(screen.getByText("Storefront")).toBeDefined();
    await user.click(
      screen.getByRole("button", { name: "Confirm delete Storefront" }),
    );

    expect(await screen.findByText("No projects yet.")).toBeDefined();
  });

  it("says why a save or a delete was refused", async () => {
    const user = userEvent.setup();
    saved = [storefront()];
    server.use(
      http.put(PROJECT_URL, () =>
        HttpResponse.json(
          { detail: "A folder is listed twice." },
          { status: 422 },
        ),
      ),
      http.delete(PROJECT_URL, () =>
        HttpResponse.json({ detail: "Project not found" }, { status: 404 }),
      ),
    );
    render(
      <>
        <SettingsProjectsPage />
        <Toaster />
      </>,
    );

    await user.click(
      await screen.findByRole("button", { name: "Edit Storefront" }),
    );
    await user.click(screen.getByRole("button", { name: "Save project" }));
    expect(await screen.findByText("A folder is listed twice.")).toBeDefined();
    await user.click(screen.getByRole("button", { name: "Cancel" }));

    await user.click(screen.getByRole("button", { name: "Delete Storefront" }));
    await user.click(
      screen.getByRole("button", { name: "Confirm delete Storefront" }),
    );
    expect(
      await screen.findByText("That project no longer exists."),
    ).toBeDefined();
  });

  it("says when the projects can't be loaded", async () => {
    server.use(
      http.get(PROJECTS_URL, () =>
        HttpResponse.json({ detail: "boom" }, { status: 500 }),
      ),
    );
    render(<SettingsProjectsPage />);

    expect(
      await screen.findByText(
        "Could not load your projects. Try again in a moment.",
        undefined,
        { timeout: 10_000 },
      ),
    ).toBeDefined();
  });
});
