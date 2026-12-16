import { shrinkPhoto } from "@/features/chat/pickFiles";
import { ApiError } from "@/lib/api/client";
import { uploadSessionFile } from "@/lib/api/workspace";
import { SignedOutError } from "@/lib/auth/errors";

import { discardSharedCopies } from "../sharedCopies";
import { uploadShared } from "../uploadShared";

const mockDelete = jest.fn();

jest.mock("expo-file-system", () => ({
  File: function File(uri: string) {
    return { delete: () => mockDelete(uri) };
  },
  Paths: {
    cache: { uri: "file:///cache/" },
    appleSharedContainers: { group: { uri: "file:///group/" } },
  },
}));
jest.mock("@/features/chat/pickFiles", () => ({ shrinkPhoto: jest.fn() }));
jest.mock("@/lib/api/workspace", () => ({ uploadSessionFile: jest.fn() }));

const pdf = {
  uri: "file:///group/report.pdf",
  name: "report.pdf",
  mimeType: "application/pdf",
  isImage: false,
};
const resized = "file:///cache/ImageManipulator/small.jpg";

beforeEach(() => jest.clearAllMocks());

test("deletes the app's shared copies and leaves foreign files alone", () => {
  discardSharedCopies([pdf, { ...pdf, uri: "file:///storage/Downloads/report.pdf" }]);
  expect(mockDelete).toHaveBeenCalledTimes(1);
  expect(mockDelete).toHaveBeenCalledWith(pdf.uri);
});

test("does not upload after a photo finishes shrinking under a stale session", async () => {
  let current = true;
  const photo = { ...pdf, isImage: true, shrinkFirst: true, mimeType: "image/png" };
  jest.mocked(shrinkPhoto).mockImplementationOnce(async () => {
    current = false;
    return { ...photo, uri: resized, shrinkFirst: false };
  });
  await expect(uploadShared(photo, () => current)).resolves.toBeNull();
  expect(uploadSessionFile).not.toHaveBeenCalled();
  expect(mockDelete).toHaveBeenCalledWith(resized);
});

test("removes a resized copy after upload failure and keeps the original for retry", async () => {
  const photo = { ...pdf, isImage: true, shrinkFirst: true, mimeType: "image/jpeg" };
  let deletionsBeforeUpload: number | undefined;
  jest.mocked(shrinkPhoto).mockResolvedValueOnce({ ...photo, uri: resized, shrinkFirst: false });
  jest.mocked(uploadSessionFile).mockImplementationOnce(async () => {
    deletionsBeforeUpload = mockDelete.mock.calls.length;
    throw new Error("offline");
  });
  await expect(uploadShared(photo, () => true)).resolves.toMatchObject({ ok: false });
  expect(deletionsBeforeUpload).toBe(0);
  expect(mockDelete).toHaveBeenCalledTimes(1);
  expect(mockDelete).toHaveBeenCalledWith(resized);
});

test("reports file refusals and lets the caller handle sign-out", async () => {
  jest.mocked(uploadSessionFile).mockRejectedValueOnce(new ApiError(413, "Too large"));
  await expect(uploadShared(pdf, () => true)).resolves.toEqual({
    ok: false,
    error: "That file is too large to attach.",
  });
  const signedOut = new SignedOutError();
  jest.mocked(uploadSessionFile).mockRejectedValueOnce(signedOut);
  await expect(uploadShared(pdf, () => true)).rejects.toBe(signedOut);
});
