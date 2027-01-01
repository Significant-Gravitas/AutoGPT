import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, expect, test, vi } from "vitest";

import {
  STOPPED,
  servePlan,
} from "@/app/(platform)/components/PlanLine/__tests__/serve-plan";
import { getListExpertIdentitiesMockHandler } from "@/app/api/__generated__/endpoints/experts/experts.msw";
import { getGetWorkspaceStorageUsageMockHandler } from "@/app/api/__generated__/endpoints/workspace/workspace.msw";
import { useTeamFileCount } from "@/app/(platform)/teams/useTeamFileCount";
import { server } from "@/mocks/mock-server";
import { environment } from "@/services/environment";
import { useOrgTeamStore } from "@/services/org-team/store";
import {
  fireEvent,
  render,
  screen,
  waitFor,
} from "@/tests/integrations/test-utils";

import { resetNavigation } from "./navigation-mock";
import { signIn } from "./signed-in";

// The Files page opened from a team's page, on that team's files alone.

vi.mock("@/lib/auth/actions", async (importActual) => ({
  ...(await importActual<typeof import("@/lib/auth/actions")>()),
  getWebSocketToken: async () => ({ token: "test-token", error: null }),
}));

vi.mock("next/navigation", async () =>
  (await import("./navigation-mock")).navigationMock(),
);

import { StorageUsage } from "../components/StorageUsage/StorageUsage";
import ArtifactsPage from "../page";

const UPLOAD_URL = `${environment.getAGPTServerBaseUrl()}/api/workspace/files/upload`;
const DESIGN = {
  id: "team-design",
  name: "Design",
  slug: null,
  isDefault: false,
  joinPolicy: "OPEN",
  orgId: "org-acme",
};

let asked: string[];

beforeEach(() => {
  signIn();
  asked = [];
  useOrgTeamStore.setState({
    activeOrgID: "org-acme",
    activeTeamID: null,
    teams: [DESIGN],
    isLoaded: true,
    isOrgOpen: true,
  });
  function note(kind: string, request: Request) {
    asked.push(`${kind} ${request.headers.get("X-Team-Id") || "home"}`);
  }
  server.use(
    getListExpertIdentitiesMockHandler([]),
    getGetWorkspaceStorageUsageMockHandler(({ request }) => {
      note("storage", request);
      return {
        used_bytes: 0,
        limit_bytes: 1_000_000_000,
        used_percent: 0,
        file_count: 0,
      };
    }),
    http.get("/api/proxy/api/workspace/files", ({ request }) => {
      note("files", request);
      return HttpResponse.json({ files: [], offset: 0, has_more: false });
    }),
    http.get("/api/proxy/api/workspace/folders", ({ request }) => {
      note("folders", request);
      return HttpResponse.json({ folders: [] });
    }),
    http.post(UPLOAD_URL, ({ request }) => {
      note("upload", request);
      return HttpResponse.json({
        file_id: "new-1",
        name: "note.txt",
        path: "/note.txt",
        mime_type: "text/plain",
        size_bytes: 3,
      });
    }),
  );
});

afterEach(() => useOrgTeamStore.setState({ teams: [], orgs: [] }));

test("lists, and adds to, the team the address names", async () => {
  resetNavigation("teamId=team-design");
  render(<ArtifactsPage />);

  expect(await screen.findByText("Your files in Design")).toBeDefined();
  await screen.findByTestId("artifacts-empty");
  fireEvent.change(screen.getByTestId("artifacts-upload-input"), {
    target: { files: [new File(["abc"], "note.txt", { type: "text/plain" })] },
  });

  await waitFor(() => expect(asked).toContain("upload team-design"));
  expect(asked).toContain("files team-design");
  expect(asked).toContain("folders team-design");
  expect(asked.filter((each) => each.endsWith("home"))).toEqual([]);
});

function CountOnTheTeamPage() {
  const { count, isLoading } = useTeamFileCount({
    orgID: "org-acme",
    teamID: "team-design",
  });
  return <p>{isLoading ? "Counting" : `${count} counted`}</p>;
}

test("a file added here is counted on the team's page", async () => {
  let files = [{ id: "f1", name: "a.txt", path: "/a.txt" }];
  server.use(
    http.get("/api/proxy/api/workspace/files", () =>
      HttpResponse.json({ files, offset: 0, has_more: false }),
    ),
  );
  resetNavigation("teamId=team-design");
  render(
    <>
      <ArtifactsPage />
      <CountOnTheTeamPage />
    </>,
  );
  expect(await screen.findByText("1 counted")).toBeDefined();

  files = [...files, { id: "new-1", name: "note.txt", path: "/note.txt" }];
  fireEvent.change(screen.getByTestId("artifacts-upload-input"), {
    target: { files: [new File(["abc"], "note.txt", { type: "text/plain" })] },
  });

  expect(await screen.findByText("2 counted")).toBeDefined();
});

test.each([
  ["the team the address names", "team-design"],
  ["every team", "all"],
])("a search in %s names a file's folder", async (_where, teamId) => {
  useOrgTeamStore.setState({ activeTeamID: "team-ops" });
  const inFolder = {
    id: "f1",
    name: "a.txt",
    path: "/a.txt",
    folder_id: "folder-1",
    organization_id: "org-acme",
    team_id: "team-design",
  };
  server.use(
    http.get("/api/proxy/api/workspace/files", ({ request }) =>
      HttpResponse.json({
        files:
          new URL(request.url).searchParams.get("q") === "a.txt"
            ? [inFolder]
            : [],
        offset: 0,
        has_more: false,
      }),
    ),
    http.get("/api/proxy/api/workspace/folders", ({ request }) =>
      HttpResponse.json({
        folders:
          request.headers.get("X-Team-Id") === "team-design"
            ? [{ id: "folder-1", name: "Logos", file_count: 1 }]
            : [],
      }),
    ),
  );
  resetNavigation(`teamId=${teamId}`);
  render(<ArtifactsPage />);
  await screen.findByTestId("artifacts-new-menu");

  fireEvent.change(await screen.findByPlaceholderText(/search/i), {
    target: { value: "a.txt" },
  });

  expect(
    (await screen.findByTestId("artifacts-source-folder")).textContent,
  ).toBe("in Logos");
});

test("shows every file when asked, even with a team open in the app", async () => {
  useOrgTeamStore.setState({ activeTeamID: "team-ops" });
  resetNavigation("teamId=team-design");
  render(<ArtifactsPage />);

  await userEvent.click(
    await screen.findByRole("button", { name: "Show all your files" }),
  );

  await waitFor(() => expect(asked).toContain("files home"));
  expect(screen.queryByText("Your files in Design")).toBeNull();
  expect(asked).not.toContain("files team-ops");
  expect(
    screen.getByText(
      "All your files, from every team. A file you add here is in no team.",
    ),
  ).toBeDefined();
});

test("counts the storage of the team the address names", async () => {
  useOrgTeamStore.setState({ activeTeamID: "team-ops" });
  resetNavigation("teamId=team-design");
  render(<StorageUsage />);

  await screen.findByTestId("storage-usage");
  expect(asked).toEqual(["storage team-design"]);
});

test("adds nothing until it knows the team", async () => {
  useOrgTeamStore.setState({ teams: [], isLoaded: false });
  resetNavigation("teamId=team-design");
  render(<ArtifactsPage />);

  await userEvent.click(await screen.findByTestId("artifacts-new-menu"));
  for (const item of await screen.findAllByRole("menuitem")) {
    expect(item.getAttribute("aria-disabled")).toBe("true");
  }

  useOrgTeamStore.setState({ teams: [DESIGN], isLoaded: true });
  await waitFor(() =>
    expect(
      screen.getByTestId("artifacts-upload-file").getAttribute("aria-disabled"),
    ).toBeNull(),
  );
});

test("opened the ordinary way, it lists the team open in the app", async () => {
  useOrgTeamStore.setState({ activeTeamID: "team-ops" });
  resetNavigation();
  render(<ArtifactsPage />);

  await waitFor(() => expect(asked).toContain("files team-ops"));
  expect(screen.queryByText(/Your files in/)).toBeNull();
});

test("waits for the person's teams, and ignores one they aren't in", async () => {
  useOrgTeamStore.setState({ teams: [], isLoaded: false });
  resetNavigation("teamId=team-gone");
  render(<ArtifactsPage />);

  expect(await screen.findByTestId("artifacts-new-menu")).toBeDefined();
  expect(asked).toEqual([]);

  useOrgTeamStore.setState({ teams: [DESIGN], isLoaded: true });

  await waitFor(() => expect(asked).toContain("files home"));
  expect(screen.queryByText(/Your files in/)).toBeNull();
});

test.each(STOPPED)(
  "takes no file once the plan has stopped (%s), but still makes folders",
  async (state, reason) => {
    useOrgTeamStore.setState({
      orgs: [
        {
          id: "org-acme",
          name: "Acme",
          slug: "acme",
          avatarUrl: null,
          isPersonal: false,
          memberCount: 3,
        },
      ],
    });
    servePlan(state);
    resetNavigation("teamId=team-design");
    render(<ArtifactsPage />);

    expect(
      await screen.findAllByRole("button", { name: /^Ask Nicholas/ }),
    ).toHaveLength(1);
    // What is off here is adding, not chats.
    expect(screen.queryByText(/Chats and workflows start/)).toBeNull();
    expect(
      (
        await screen.findByRole<HTMLButtonElement>("button", {
          name: "Upload a file",
        })
      ).disabled,
    ).toBe(true);

    await userEvent.click(screen.getByTestId("artifacts-new-menu"));
    const upload = await screen.findByRole("menuitem", {
      name: `Upload file ${reason}`,
    });
    expect(upload.getAttribute("aria-disabled")).toBe("true");
    await userEvent.click(screen.getByRole("menuitem", { name: "New folder" }));
    expect(await screen.findByRole("dialog")).toBeDefined();
  },
);
