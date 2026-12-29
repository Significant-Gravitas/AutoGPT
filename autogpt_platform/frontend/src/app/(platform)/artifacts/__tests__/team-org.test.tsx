import { leaveCompany, openCompany } from "@/tests/integrations/company";
import {
  fireEvent,
  render,
  screen,
  waitFor,
} from "@/tests/integrations/test-utils";
import { getListExpertIdentitiesMockHandler } from "@/app/api/__generated__/endpoints/experts/experts.msw";
import {
  getGetWorkspaceStorageUsageMockHandler,
  getListWorkspaceFoldersMockHandler,
} from "@/app/api/__generated__/endpoints/workspace/workspace.msw";
import type { WorkspaceFileItem } from "@/app/api/__generated__/models/workspaceFileItem";
import { Toaster } from "@/components/molecules/Toast/toaster";
import { server } from "@/mocks/mock-server";
import { environment } from "@/services/environment";
import { useOrgTeamStore } from "@/services/org-team/store";
import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, expect, test, vi } from "vitest";

// The Files page in a team organization: what it uploads, lists, shows and
// deletes is in that organization, and a file made in one of its teams is
// reached there, never in the person's own workspace.

vi.mock("@/lib/auth/actions", async (importActual) => ({
  ...(await importActual<typeof import("@/lib/auth/actions")>()),
  getWebSocketToken: async () => ({ token: "test-token", error: null }),
}));

vi.mock("next/navigation", () => ({
  useRouter: () => ({ push: vi.fn(), replace: vi.fn(), prefetch: vi.fn() }),
  usePathname: () => "/artifacts",
  useSearchParams: () => new URLSearchParams(),
  useParams: () => ({}),
}));

import { FILE_DRAG_MIME } from "../components/WorkspaceFolders/drag";
import ArtifactsPage from "../page";

function renderPage() {
  render(
    <>
      <ArtifactsPage />
      <Toaster />
    </>,
  );
}

const FILES_URL = "/api/proxy/api/workspace/files";
const UPLOAD_URL = `${environment.getAGPTServerBaseUrl()}/api/workspace/files/upload`;

function teamFile(overrides: Partial<WorkspaceFileItem>): WorkspaceFileItem {
  return {
    id: "file-alpha",
    name: "alpha.png",
    path: "/sessions/chat-1/alpha.png",
    mime_type: "image/png",
    size_bytes: 1024,
    folder_id: null,
    metadata: {},
    origin: "generated",
    created_at: "2026-12-01T00:00:00Z",
    organization_id: "org-acme",
    team_id: "team-alpha",
    ...overrides,
  };
}

function scopeOf(request: Request) {
  return [request.headers.get("X-Org-Id"), request.headers.get("X-Team-Id")];
}

function listFiles(files: WorkspaceFileItem[]) {
  const listed: { includesTeams: string | null; orgID: string | null }[] = [];
  server.use(
    http.get(FILES_URL, ({ request }) => {
      listed.push({
        includesTeams: new URL(request.url).searchParams.get(
          "include_team_files",
        ),
        orgID: request.headers.get("X-Org-Id"),
      });
      return HttpResponse.json({ files, offset: 0, has_more: false });
    }),
  );
  return listed;
}

beforeEach(() => {
  openCompany();
  server.use(
    getListExpertIdentitiesMockHandler([]),
    getListWorkspaceFoldersMockHandler({ folders: [] }),
    getGetWorkspaceStorageUsageMockHandler({
      used_bytes: 0,
      limit_bytes: 1_000_000_000,
      used_percent: 0,
      file_count: 0,
    }),
  );
});

afterEach(() => {
  vi.unstubAllGlobals();
  leaveCompany();
});

test("says whose files these are without calling experts a team", async () => {
  listFiles([]);
  renderPage();

  expect(
    await screen.findByText(
      "Find here every file made by Otto and your experts, or uploaded by you.",
    ),
  ).toBeDefined();
  expect(
    await screen.findByText(
      "Files your experts make and files you upload will show up here.",
    ),
  ).toBeDefined();
});

test("an upload goes to the organization that is open", async () => {
  listFiles([]);
  const uploads: (string | null)[] = [];
  server.use(
    http.post(UPLOAD_URL, ({ request }) => {
      uploads.push(request.headers.get("X-Org-Id"));
      return HttpResponse.json({
        file_id: "new-1",
        name: "note.txt",
        path: "/note.txt",
        mime_type: "text/plain",
        size_bytes: 3,
      });
    }),
  );
  renderPage();
  await screen.findByTestId("artifacts-empty");

  fireEvent.change(screen.getByTestId("artifacts-upload-input"), {
    target: { files: [new File(["abc"], "note.txt", { type: "text/plain" })] },
  });

  await waitFor(() => expect(uploads).toEqual(["org-acme"]));
  expect(await screen.findByText("File uploaded")).toBeDefined();
});

test("no upload is offered before the workspace loads", async () => {
  useOrgTeamStore.setState({ activeOrgID: null, isLoaded: false });
  renderPage();

  fireEvent.pointerDown(
    await screen.findByTestId("artifacts-new-menu"),
    new PointerEvent("pointerdown", { button: 0, bubbles: true }),
  );

  const upload = await screen.findByTestId("artifacts-upload-file");
  expect(upload.getAttribute("aria-disabled")).toBe("true");
});

test("files made in the person's teams are listed, with their own thumbnails", async () => {
  const listed = listFiles([teamFile({})]);

  renderPage();

  const thumbnail = await screen.findByTestId("artifacts-thumbnail");
  expect(listed[0]).toEqual({ includesTeams: "true", orgID: "org-acme" });
  expect(thumbnail.querySelector("img")?.getAttribute("src")).toBe(
    "/api/workspace/files/file-alpha/preview?w=96&organizationId=org-acme&teamId=team-alpha",
  );
});

test("deleting a selection deletes each file where it is kept", async () => {
  listFiles([
    teamFile({ id: "home", name: "home.txt", team_id: null }),
    teamFile({ id: "alpha", name: "alpha.txt" }),
  ]);
  vi.stubGlobal(
    "confirm",
    vi.fn(() => true),
  );
  const deleted: Record<string, (string | null)[]> = {};
  server.use(
    http.delete(`${FILES_URL}/:fileId`, ({ params, request }) => {
      deleted[String(params.fileId)] = scopeOf(request);
      return HttpResponse.json({ deleted: true });
    }),
  );
  renderPage();
  fireEvent.click(await screen.findByLabelText("Select home.txt"));
  fireEvent.click(await screen.findByLabelText("Select alpha.txt"));

  fireEvent.click(await screen.findByTestId("artifacts-selection-delete"));

  await waitFor(() =>
    expect(deleted).toEqual({
      home: ["org-acme", null],
      alpha: ["org-acme", "team-alpha"],
    }),
  );
});

test("dropping a team's file on another workspace's folder says it wasn't moved", async () => {
  listFiles([teamFile({ name: "alpha.txt", mime_type: "text/plain" })]);
  server.use(
    getListWorkspaceFoldersMockHandler({
      folders: [
        {
          id: "folder-home",
          workspace_id: "ws-1",
          name: "Reports",
          file_count: 0,
          created_at: new Date("2026-12-01T00:00:00Z"),
          updated_at: new Date("2026-12-01T00:00:00Z"),
        },
      ],
    }),
    // The server moves only the files kept where the folder is.
    http.post("/api/proxy/api/workspace/folders/files/bulk-move", () =>
      HttpResponse.json([]),
    ),
  );
  renderPage();
  const folder = await screen.findByTestId("workspace-folder");

  fireEvent.drop(folder, {
    dataTransfer: {
      types: [FILE_DRAG_MIME],
      getData: () => "file-alpha",
    },
  });

  expect(await screen.findByText("This file wasn't moved")).toBeDefined();
  expect(screen.queryByText("File moved")).toBeNull();
});
