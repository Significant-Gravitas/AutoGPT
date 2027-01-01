import { http, HttpResponse } from "msw";
import { expect, it, vi } from "vitest";

import type { WorkspaceFileItem } from "@/app/api/__generated__/models/workspaceFileItem";
import { server } from "@/mocks/mock-server";
import {
  fireEvent,
  render,
  screen,
  waitFor,
} from "@/tests/integrations/test-utils";

import { FilePreviewCard } from "./FilePreviewCard";
import { FileThumbnail } from "./FileThumbnail";

const PICTURE = {
  id: "file-1",
  name: "banner.png",
  path: "/banner.png",
  mime_type: "image/png",
  size_bytes: 2048,
  metadata: {},
  created_at: new Date("2026-12-01T00:00:00Z"),
  organization_id: "org-acme",
  team_id: null,
} as unknown as WorkspaceFileItem;

// Without a plan, or with a canceled one, the server refuses a file's small
// picture. The file itself still opens.
it("shows the plain icon in a row where the small picture is refused", () => {
  const { container } = render(<FileThumbnail file={PICTURE} />);
  fireEvent.error(container.querySelector("img")!);
  expect(container.querySelector("img")).toBeNull();
  expect(container.querySelector("svg")).not.toBeNull();
});

it("shows the plain icon on the card, and no error", async () => {
  const refused = vi.fn();
  server.use(
    http.get("*/api/workspace/files/file-1/preview", () => {
      refused();
      return HttpResponse.json({ detail: "No plan" }, { status: 402 });
    }),
  );
  render(<FilePreviewCard file={PICTURE} />);
  expect(screen.getByTestId("artifacts-preview-loading")).toBeDefined();

  await waitFor(() => expect(refused).toHaveBeenCalled());
  await waitFor(() =>
    expect(screen.queryByTestId("artifacts-preview-loading")).toBeNull(),
  );
  expect(screen.queryByRole("img")).toBeNull();
  expect(screen.queryByText(/No plan|wrong|error/i)).toBeNull();
});
