import { beforeEach, describe, expect, test, vi } from "vitest";

import {
  fireEvent,
  render,
  screen,
  waitFor,
  within,
} from "@/tests/integrations/test-utils";
import { server } from "@/mocks/mock-server";
import { resetNavigation } from "./navigation-mock";
import { getListExpertIdentitiesMockHandler } from "@/app/api/__generated__/endpoints/experts/experts.msw";
import {
  getGetWorkspaceStorageUsageMockHandler,
  getListWorkspaceFilesMockHandler,
  getListWorkspaceFoldersMockHandler,
} from "@/app/api/__generated__/endpoints/workspace/workspace.msw";
import type { ExpertIdentity } from "@/app/api/__generated__/models/expertIdentity";
import type { WorkspaceFolder } from "@/app/api/__generated__/models/workspaceFolder";
import type { WorkspaceFileItem } from "@/app/api/__generated__/models/workspaceFileItem";

vi.mock("@/lib/direct-upload", () => ({ uploadFileDirect: vi.fn() }));

const notFoundMock = vi.hoisted(() => vi.fn());
vi.mock("next/navigation", async () => {
  const { navigationMock } = await import("./navigation-mock");
  return navigationMock({ onNotFound: notFoundMock });
});

vi.mock("framer-motion", async (importActual) => {
  const actual = await importActual<typeof import("framer-motion")>();
  return { ...actual, useReducedMotion: () => true };
});

import ArtifactsPage from "../page";

const NOVA: ExpertIdentity = {
  id: "expert-a",
  name: "Nova",
  avatar_url: null,
  role: "Analyst",
  is_archived: false,
};

function makeFile(
  overrides: Partial<WorkspaceFileItem> = {},
): WorkspaceFileItem {
  return {
    id: "file-base",
    name: "report.md",
    path: "/report.md",
    mime_type: "text/markdown",
    size_bytes: 1024,
    metadata: {},
    origin: "generated",
    created_at: "2026-05-01T09:30:00Z",
    ...overrides,
  };
}

// Same name, same size, same day: only where they came from tells them apart.
const SAME_NAME_FILES = [
  makeFile({
    id: "f-otto",
    path: "/sessions/s-otto/report.md",
    session_id: "s-otto",
    session_title: "Q3 revenue plan",
  }),
  makeFile({
    id: "f-expert",
    path: "/sessions/s-nova/report.md",
    expert_id: "expert-a",
    session_id: "s-nova",
    session_title: "Launch checklist",
  }),
  makeFile({ id: "f-upload", origin: "uploaded" }),
  makeFile({ id: "f-builder" }),
];

function makeFolder(overrides: Partial<WorkspaceFolder>): WorkspaceFolder {
  return {
    id: "fld",
    workspace_id: "ws-1",
    name: "Folder",
    file_count: 1,
    created_at: "2026-05-01T00:00:00Z" as unknown as Date,
    updated_at: "2026-05-01T00:00:00Z" as unknown as Date,
    ...overrides,
  };
}

function useListing(files: WorkspaceFileItem[]) {
  server.use(
    getGetWorkspaceStorageUsageMockHandler({
      used_bytes: 0,
      limit_bytes: 1_000_000_000,
      used_percent: 0,
      file_count: 0,
    }),
    getListExpertIdentitiesMockHandler([NOVA]),
    getListWorkspaceFilesMockHandler({ files, offset: 0, has_more: false }),
  );
}

beforeEach(() => {
  resetNavigation();
});

describe("ArtifactsPage - file source", () => {
  test("rows with the same name say which chat or source they came from", async () => {
    server.use(getListWorkspaceFoldersMockHandler({ folders: [] }));
    useListing(SAME_NAME_FILES);

    render(<ArtifactsPage />);

    const rows = await screen.findAllByTestId("artifacts-list-item");
    expect(rows).toHaveLength(4);

    const otto = within(rows[0]);
    expect(otto.getByTestId("artifacts-source-label").textContent).toBe("Otto");
    const ottoChat = otto.getByTestId("artifacts-source-chat");
    expect(ottoChat.textContent).toBe("Q3 revenue plan");
    expect(ottoChat.getAttribute("href")).toBe("/copilot?sessionId=s-otto");

    // The expert badge already names the expert, so only the chat is added.
    const expert = within(rows[1]);
    await expert.findByTestId("artifacts-expert-badge");
    expect(expert.queryByTestId("artifacts-source-label")).toBeNull();
    expect(expert.getByTestId("artifacts-source-chat").textContent).toBe(
      "Launch checklist",
    );

    expect(
      within(rows[2]).getByTestId("artifacts-source-label").textContent,
    ).toBe("Upload");
    expect(
      within(rows[3]).getByTestId("artifacts-source-label").textContent,
    ).toBe("Builder");
    expect(within(rows[3]).queryByTestId("artifacts-source-chat")).toBeNull();
  });

  test("clicking the chat link does not open the file", async () => {
    server.use(getListWorkspaceFoldersMockHandler({ folders: [] }));
    useListing([SAME_NAME_FILES[0]]);

    render(<ArtifactsPage />);

    fireEvent.click(await screen.findByTestId("artifacts-source-chat"));
    expect(screen.queryByTestId("file-viewer")).toBeNull();
  });

  test("the card grid shows the source and the full date and time", async () => {
    server.use(getListWorkspaceFoldersMockHandler({ folders: [] }));
    useListing(SAME_NAME_FILES);

    render(<ArtifactsPage />);

    fireEvent.click(await screen.findByTestId("artifacts-view-grid"));
    const cards = await screen.findAllByTestId("artifacts-list-item");
    expect(cards).toHaveLength(4);
    expect(
      within(cards[0]).getByTestId("artifacts-source-chat").textContent,
    ).toBe("Q3 revenue plan");
    expect(
      within(cards[2]).getByTestId("artifacts-source-label").textContent,
    ).toBe("Upload");
    expect(
      within(cards[0]).getByTestId("artifacts-card-date").getAttribute("title"),
    ).toMatch(/2026/);
  });

  test("a search across folders names each file's folder", async () => {
    server.use(
      getListWorkspaceFoldersMockHandler({
        folders: [
          makeFolder({ id: "fo-parent", name: "Reports" }),
          makeFolder({ id: "fo-child", name: "2026", parent_id: "fo-parent" }),
        ],
      }),
    );
    useListing([
      makeFile({ id: "in-folder", folder_id: "fo-child" }),
      makeFile({ id: "at-root" }),
    ]);

    render(<ArtifactsPage />);

    fireEvent.change(await screen.findByPlaceholderText(/search/i), {
      target: { value: "report" },
    });

    await waitFor(() => {
      expect(screen.getAllByTestId("artifacts-source-folder")).toHaveLength(1);
    });
    expect(screen.getByTestId("artifacts-source-folder").textContent).toBe(
      "in Reports / 2026",
    );
  });
});
