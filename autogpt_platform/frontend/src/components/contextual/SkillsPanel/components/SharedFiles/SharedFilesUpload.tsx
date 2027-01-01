"use client";

import { WorkButton } from "@/app/(platform)/components/PlanLine/WorkButton";
import { useOrgWork } from "@/services/org-team/useOrgWork";
import { Button } from "@/components/atoms/Button/Button";
import { Folder01Icon, Upload03Icon } from "@hugeicons/core-free-icons";
import { useRef } from "react";
import { useSharedFileUpload } from "./useSharedFileUpload";

// Not in React's input types, so it is spread onto the element.
const FOLDER_PICKER = { webkitdirectory: "" };

export function SharedFilesUpload() {
  const { upload, progress } = useSharedFileUpload();
  const { offReason } = useOrgWork();
  const filesRef = useRef<HTMLInputElement>(null);
  const folderRef = useRef<HTMLInputElement>(null);

  function handleChange(event: React.ChangeEvent<HTMLInputElement>) {
    const picked = Array.from(event.target.files ?? []);
    // Reset so re-picking the same files fires onChange again.
    event.target.value = "";
    if (picked.length > 0) upload(picked);
  }

  return (
    <div className="flex flex-shrink-0 items-center gap-2">
      <input
        ref={filesRef}
        type="file"
        multiple
        className="hidden"
        onChange={handleChange}
        data-testid="shared-files-input"
      />
      <input
        {...FOLDER_PICKER}
        ref={folderRef}
        type="file"
        className="hidden"
        onChange={handleChange}
        data-testid="shared-folder-input"
      />
      <WorkButton
        offReason={offReason}
        variant="secondary"
        size="small"
        disabled={progress !== null}
        leadingIcon={Upload03Icon}
        onClick={() => filesRef.current?.click()}
      >
        Add files
      </WorkButton>
      <WorkButton
        offReason={offReason}
        variant="secondary"
        size="small"
        loading={progress !== null}
        leadingIcon={Folder01Icon}
        onClick={() => folderRef.current?.click()}
      >
        {progress ?? "Add folder"}
      </WorkButton>
    </div>
  );
}
