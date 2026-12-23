import { beforeEach, describe, expect, test, vi } from "vitest";

import {
  fireEvent,
  render,
  screen,
  within,
} from "@/tests/integrations/test-utils";
import { server } from "@/mocks/mock-server";
import { http, HttpResponse } from "msw";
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
    // Listed where it was written: the chat opens there too.
    organization_id: "org-1",
    team_id: "team-1",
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
  // Made in a chat the API names no longer: deleted, or not the viewer's to
  // open from here.
  makeFile({ id: "f-unavailable", path: "/sessions/s-other/report.md" }),
];

const OTTO_FILE = SAME_NAME_FILES[0];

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

function usePageHandlers() {
  server.use(
    getGetWorkspaceStorageUsageMockHandler({
      used_bytes: 0,
      limit_bytes: 1_000_000_000,
      used_percent: 0,
      file_count: 0,
    }),
    getListExpertIdentitiesMockHandler([NOVA]),
  );
}

function useListing(files: WorkspaceFileItem[]) {
  usePageHandlers();
  server.use(
    getListWorkspaceFoldersMockHandler({ folders: [] }),
    getListWorkspaceFilesMockHandler({ files, offset: 0, has_more: false }),
  );
}

async function showGrid() {
  fireEvent.click(await screen.findByTestId("artifacts-view-grid"));
  return screen.findAllByTestId("artifacts-list-item");
}

beforeEach(() => {
  resetNavigation();
});

describe("ArtifactsPage - file source", () => {
  test("rows with the same name say which chat or source they came from", async () => {
    useListing(SAME_NAME_FILES);

    render(<ArtifactsPage />);

    const rows = await screen.findAllByTestId("artifacts-list-item");
    expect(rows).toHaveLength(5);

    const otto = within(rows[0]);
    expect(otto.getByTestId("artifacts-source-label").textContent).toBe("Otto");
    const ottoChat = otto.getByTestId("artifacts-source-chat");
    expect(ottoChat.textContent).toBe("Q3 revenue plan");
    expect(ottoChat.getAttribute("href")).toBe(
      "/copilot?sessionId=s-otto&organizationId=org-1&teamId=team-1",
    );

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

  test("a file from a chat the viewer can't open says so without calling the chat deleted", async () => {
    useListing(SAME_NAME_FILES);

    render(<ArtifactsPage />);

    const rows = await screen.findAllByTestId("artifacts-list-item");
    const unavailable = within(rows[4]);
    expect(unavailable.getByTestId("artifacts-source-label").textContent).toBe(
      "Chat unavailable",
    );
    expect(unavailable.queryByTestId("artifacts-source-chat")).toBeNull();
    expect(screen.queryByText(/deleted/i)).toBeNull();
  });

  test("in the list, the chat link opens only the chat and the rest of the line opens the file", async () => {
    useListing([OTTO_FILE]);

    render(<ArtifactsPage />);

    fireEvent.click(await screen.findByTestId("artifacts-source-chat"));
    expect(screen.queryByTestId("file-viewer")).toBeNull();

    // The viewer opens in the same render as the click that opens it, so its
    // absence above is the link's doing, not a viewer still on its way.
    fireEvent.click(screen.getByTestId("artifacts-source-label"));
    expect(screen.getByTestId("file-viewer")).toBeDefined();
  });

  test("the card grid shows the source and the full date and time", async () => {
    useListing(SAME_NAME_FILES);

    render(<ArtifactsPage />);

    const cards = await showGrid();
    expect(cards).toHaveLength(5);
    expect(
      within(cards[0]).getByTestId("artifacts-source-chat").textContent,
    ).toBe("Q3 revenue plan");
    expect(
      within(cards[2]).getByTestId("artifacts-source-label").textContent,
    ).toBe("Upload");
    expect(
      within(cards[4]).getByTestId("artifacts-source-label").textContent,
    ).toBe("Chat unavailable");
    expect(
      within(cards[0]).getByTestId("artifacts-card-date").getAttribute("title"),
    ).toMatch(/2026/);
  });

  test.each([
    ["source line", "artifacts-source-label"],
    ["date", "artifacts-card-date"],
  ])("clicking a card's %s opens the file", async (_part, testId) => {
    useListing([OTTO_FILE]);

    render(<ArtifactsPage />);

    const [card] = await showGrid();
    fireEvent.click(within(card).getByTestId(testId));
    expect(screen.getByTestId("file-viewer")).toBeDefined();
  });

  test("on a card, the chat link opens only the chat", async () => {
    useListing([OTTO_FILE]);

    render(<ArtifactsPage />);

    const [card] = await showGrid();
    fireEvent.click(within(card).getByTestId("artifacts-source-chat"));
    expect(screen.queryByTestId("file-viewer")).toBeNull();

    // As in the list: a click that opens the file does so in the same render.
    fireEvent.click(within(card).getByTestId("artifacts-source-label"));
    expect(screen.getByTestId("file-viewer")).toBeDefined();
  });

  test("on a card, the actions menu and its dialogs leave the file closed", async () => {
    useListing([OTTO_FILE]);

    render(<ArtifactsPage />);

    const [card] = await showGrid();
    const menu = within(card).getByTestId("artifacts-card-menu");
    fireEvent.pointerDown(menu, { button: 0 });
    fireEvent.click(menu);
    fireEvent.click(await screen.findByTestId("artifacts-rename-menu"));
    fireEvent.click(await screen.findByLabelText(/file name/i));

    expect(screen.queryByTestId("file-viewer")).toBeNull();
    expect(screen.getByLabelText(/file name/i)).toBeDefined();
  });

  test("a search across folders names each file's folder", async () => {
    usePageHandlers();
    const inFolder = makeFile({ id: "in-folder", folder_id: "fo-child" });
    const atRoot = makeFile({ id: "at-root" });
    server.use(
      getListWorkspaceFoldersMockHandler({
        folders: [
          makeFolder({ id: "fo-parent", name: "Reports" }),
          makeFolder({ id: "fo-child", name: "2026", parent_id: "fo-parent" }),
        ],
      }),
      // Only the search reaches into folders, so only its answer holds the
      // file that lives in one.
      http.get("/api/proxy/api/workspace/files", ({ request }) => {
        const query = new URL(request.url).searchParams.get("q");
        const files = query === "report" ? [inFolder, atRoot] : [atRoot];
        return HttpResponse.json({ files, offset: 0, has_more: false });
      }),
    );

    render(<ArtifactsPage />);

    expect(await screen.findAllByTestId("artifacts-list-item")).toHaveLength(1);
    expect(screen.queryByTestId("artifacts-source-folder")).toBeNull();

    fireEvent.change(screen.getByPlaceholderText(/search/i), {
      target: { value: "report" },
    });

    const folders = await screen.findAllByTestId("artifacts-source-folder");
    expect(folders).toHaveLength(1);
    expect(folders[0].textContent).toBe("in Reports / 2026");
    expect(screen.getAllByTestId("artifacts-list-item")).toHaveLength(2);
  });
});
