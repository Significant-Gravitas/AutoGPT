import type { WorkspaceFileItem } from "@/app/api/__generated__/models/workspaceFileItem";
import { server } from "@/mocks/mock-server";
import { render, screen } from "@/tests/integrations/test-utils";
import { http, HttpResponse } from "msw";
import { expect, test } from "vitest";
import { ExpertFilesSection } from "../ExpertFilesSection";

test("an expert's files from a team's chats are listed and open where they are kept", async () => {
  const file: WorkspaceFileItem = {
    id: "file-alpha",
    name: "brief.txt",
    path: "/sessions/chat-1/brief.txt",
    mime_type: "text/plain",
    size_bytes: 12,
    folder_id: null,
    metadata: {},
    origin: "generated",
    created_at: "2026-12-01T00:00:00Z",
    organization_id: "org-acme",
    team_id: "team-alpha",
  };
  const asked: (string | null)[] = [];
  server.use(
    http.get("/api/proxy/api/workspace/files", ({ request }) => {
      asked.push(new URL(request.url).searchParams.get("include_team_files"));
      return HttpResponse.json({ files: [file], offset: 0, has_more: false });
    }),
  );

  render(<ExpertFilesSection expertId="expert-1" expertName="Ada" />);

  const row = await screen.findByRole("link", { name: /brief\.txt/ });
  expect(row.getAttribute("href")).toBe(
    "/api/workspace/files/file-alpha/download?organizationId=org-acme&teamId=team-alpha",
  );
  expect(asked).toEqual(["true"]);
});
