import { beforeEach, describe, expect, test, vi } from "vitest";

const { uploadFileDirectMock, bulkMoveMock } = vi.hoisted(() => ({
  uploadFileDirectMock: vi.fn(),
  bulkMoveMock: vi.fn(),
}));

vi.mock("@/lib/direct-upload", () => ({
  uploadFileDirect: uploadFileDirectMock,
}));

vi.mock("@/app/api/__generated__/endpoints/workspace/workspace", () => ({
  bulkMoveWorkspaceFiles: bulkMoveMock,
}));

import { uploadFiles } from "./helpers";

function makeFile(name: string) {
  return new File(["x"], name, { type: "text/plain" });
}

const TEAM_SCOPE = { organizationId: "org-1", teamId: null };

describe("uploadFiles", () => {
  beforeEach(() => {
    uploadFileDirectMock.mockReset();
    bulkMoveMock.mockReset();
    uploadFileDirectMock.mockImplementation(async (file: File) => ({
      file_id: `id-${file.name}`,
      name: file.name,
      path: `/${file.name}`,
      mime_type: file.type,
      size_bytes: file.size,
    }));
    bulkMoveMock.mockImplementation(async ({ file_ids }) => ({
      status: 200,
      data: file_ids.map((id: string) => ({ id })),
    }));
  });

  test("uploads to the root without moving when no folder is selected", async () => {
    const outcome = await uploadFiles(
      [makeFile("a.txt"), makeFile("b.txt")],
      null,
      TEAM_SCOPE,
    );

    expect(outcome).toEqual({ uploaded: 2, leftAtRoot: [], failed: [] });
    expect(bulkMoveMock).not.toHaveBeenCalled();
  });

  test("uploads and moves each file in the workspace it was given", async () => {
    const outcome = await uploadFiles([makeFile("a.txt")], "fld-1", TEAM_SCOPE);

    expect(outcome.uploaded).toBe(1);
    expect(uploadFileDirectMock).toHaveBeenCalledWith(
      expect.objectContaining({ name: "a.txt" }),
      undefined,
      TEAM_SCOPE,
    );
    expect(bulkMoveMock).toHaveBeenCalledWith(
      { file_ids: ["id-a.txt"], folder_id: "fld-1" },
      { headers: { "X-Org-Id": "org-1", "X-Team-Id": "" } },
    );
  });

  test("keeps a file counted as uploaded when the move fails", async () => {
    bulkMoveMock.mockResolvedValueOnce({ status: 422, data: {} });

    const outcome = await uploadFiles([makeFile("a.txt")], "fld-1", TEAM_SCOPE);

    expect(outcome).toEqual({ uploaded: 1, leftAtRoot: ["a.txt"], failed: [] });
  });

  test("says a file is at the root when the folder didn't take it", async () => {
    bulkMoveMock.mockResolvedValueOnce({ status: 200, data: [] });

    const outcome = await uploadFiles([makeFile("a.txt")], "fld-1", TEAM_SCOPE);

    expect(outcome).toEqual({ uploaded: 1, leftAtRoot: ["a.txt"], failed: [] });
  });

  test("treats a thrown move as left at root", async () => {
    bulkMoveMock.mockRejectedValueOnce(new Error("network"));

    const outcome = await uploadFiles([makeFile("a.txt")], "fld-1", TEAM_SCOPE);

    expect(outcome.leftAtRoot).toEqual(["a.txt"]);
    expect(outcome.failed).toEqual([]);
  });

  test("reports upload errors per file and keeps going", async () => {
    uploadFileDirectMock.mockRejectedValueOnce(new Error("Too large"));

    const outcome = await uploadFiles(
      [makeFile("big.bin"), makeFile("ok.txt")],
      null,
      TEAM_SCOPE,
    );

    expect(outcome.uploaded).toBe(1);
    expect(outcome.failed).toEqual([{ name: "big.bin", message: "Too large" }]);
  });
});
