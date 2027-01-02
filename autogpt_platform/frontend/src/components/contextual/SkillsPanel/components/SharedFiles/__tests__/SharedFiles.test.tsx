import { getListCopilotSharedFilesMockHandler } from "@/app/api/__generated__/endpoints/skills/skills.msw";
import { server } from "@/mocks/mock-server";
import {
  fireEvent,
  render,
  screen,
  waitFor,
} from "@/tests/integrations/test-utils";
import { http, HttpResponse } from "msw";
import { beforeEach, describe, expect, test, vi } from "vitest";
import { SharedFiles } from "../SharedFiles";

const toastMock = vi.fn();
vi.mock("@/components/molecules/Toast/use-toast", async (importOriginal) => {
  const actual =
    await importOriginal<
      typeof import("@/components/molecules/Toast/use-toast")
    >();
  return { ...actual, useToast: () => ({ toast: toastMock }) };
});

function picked(relativePath: string, content = "text") {
  const file = new File([content], relativePath.split("/").at(-1) ?? "file");
  Object.defineProperty(file, "webkitRelativePath", { value: relativePath });
  return file;
}

function pickFolder(files: File[]) {
  fireEvent.change(screen.getByTestId("shared-folder-input"), {
    target: { files },
  });
}

describe("SharedFiles", () => {
  beforeEach(() => {
    toastMock.mockClear();
    server.use(
      getListCopilotSharedFilesMockHandler([
        { path: "scripts/run.sh", size_bytes: 2048, used_by: ["dev", "qa"] },
      ]),
    );
  });

  test("lists each file with its size and the skills using it", async () => {
    render(<SharedFiles />);

    expect(await screen.findByText("scripts/run.sh")).toBeDefined();
    expect(screen.getByText("2 KB · Used by dev, qa")).toBeDefined();
  });

  test("uploads a _shared folder by its inner paths, without caches", async () => {
    const saved: string[] = [];
    server.use(
      http.put("*/api/skills/_shared/*", ({ request }) => {
        const url = new URL(request.url);
        const path = url.pathname.split("/_shared/")[1];
        saved.push(`${path} ${url.searchParams.get("is_executable")}`);
        return HttpResponse.json({ path, size_bytes: 4 });
      }),
    );
    render(<SharedFiles />);

    pickFolder([
      picked("_shared/style guide.md"),
      picked("_shared/hooks/nudge.sh", "#!/bin/sh"),
      picked("_shared/scripts/.pytest_cache/README.md"),
      picked("_shared/scripts/__pycache__/x.pyc"),
    ]);

    await waitFor(() =>
      expect(toastMock).toHaveBeenCalledWith({
        title: "Uploaded 2 shared file(s)",
      }),
    );
    expect(saved).toEqual(["style%20guide.md false", "hooks/nudge.sh true"]);
  });

  test("reports the files the server refused", async () => {
    server.use(
      http.put("*/api/skills/_shared/*", () =>
        HttpResponse.json({ detail: "too big" }, { status: 413 }),
      ),
    );
    render(<SharedFiles />);

    pickFolder([picked("references/a.md")]);

    await waitFor(() =>
      expect(toastMock).toHaveBeenCalledWith({
        title: "1 of 1 file(s) were not uploaded",
        description: "references/a.md: too big",
        variant: "destructive",
      }),
    );
  });

  test("deletes a file after confirming", async () => {
    const deleted: string[] = [];
    server.use(
      http.delete("*/api/skills/_shared/*", ({ request }) => {
        deleted.push(new URL(request.url).pathname.split("/_shared/")[1]);
        return new HttpResponse(null, { status: 204 });
      }),
    );
    render(<SharedFiles />);

    fireEvent.click(await screen.findByLabelText("Delete scripts/run.sh"));
    fireEvent.click(screen.getByTestId("shared-file-confirm-delete"));

    await waitFor(() =>
      expect(toastMock).toHaveBeenCalledWith({
        title: 'Deleted "scripts/run.sh"',
      }),
    );
    expect(deleted).toEqual(["scripts/run.sh"]);
  });

  test("says why a file in use cannot be deleted", async () => {
    server.use(
      http.delete("*/api/skills/_shared/*", () =>
        HttpResponse.json({ detail: "used by dev" }, { status: 409 }),
      ),
    );
    render(<SharedFiles />);

    fireEvent.click(await screen.findByLabelText("Delete scripts/run.sh"));
    fireEvent.click(screen.getByTestId("shared-file-confirm-delete"));

    await waitFor(() =>
      expect(toastMock).toHaveBeenCalledWith({
        title: "Failed to delete file",
        description: "used by dev",
        variant: "destructive",
      }),
    );
  });
});
