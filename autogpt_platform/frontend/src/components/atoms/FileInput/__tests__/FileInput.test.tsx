import { fireEvent, render, screen } from "@/tests/integrations/test-utils";
import { expect, it, vi } from "vitest";

import { FileInput } from "../FileInput";

it.each([
  ["takes a dropped file", null, 1],
  [
    "takes none while uploading is off",
    "Read-only until Acme's plan is renewed",
    0,
  ],
])("%s", (_what, uploadOffReason, uploads) => {
  const onUploadFile = vi.fn().mockResolvedValue({
    file_name: "notes.txt",
    size: 7,
    content_type: "text/plain",
    file_uri: "workspace://file-a",
  });
  render(
    <FileInput
      mode="upload"
      onUploadFile={onUploadFile}
      uploadProgress={0}
      onChange={() => {}}
      uploadOffReason={uploadOffReason}
    />,
  );
  expect(
    screen.getByRole<HTMLButtonElement>("button", { name: "Browse File" })
      .disabled,
  ).toBe(uploads === 0);

  fireEvent.drop(screen.getByText("Choose a file or drag and drop it here"), {
    dataTransfer: { files: [new File(["content"], "notes.txt")] },
  });

  expect(onUploadFile).toHaveBeenCalledTimes(uploads);
});
