import { startsWhen } from "@/app/(platform)/components/PlanLine/plan-line-words";
import { useOrgWork } from "@/services/org-team/useOrgWork";
import { Flag, useGetFlag } from "@/services/feature-flags/use-get-flag";
import { ChangeEvent, useRef } from "react";
import { useCopilotModal } from "../../../useCopilotModal";
import { nameCapturedPhotos } from "../helpers";
import { useIsTouchDevice } from "../useIsTouchDevice";

interface Args {
  onFilesSelected: (files: File[]) => void;
}

export function useComposerPlusMenu({ onFilesSelected }: Args) {
  const fileInputRef = useRef<HTMLInputElement>(null);
  const cameraInputRef = useRef<HTMLInputElement>(null);
  const { openModal } = useCopilotModal();
  // The open organization, which connecting goes by whatever chat it starts in.
  const { stoppedPlan, orgName } = useOrgWork();
  const showWorkspaceOption = useGetFlag(Flag.CHAT_WORKSPACE_FILES);
  const showCameraOption = useIsTouchDevice();

  function openFilePicker() {
    fileInputRef.current?.click();
  }

  function openCamera() {
    cameraInputRef.current?.click();
  }

  function handleFileChange(e: ChangeEvent<HTMLInputElement>) {
    const files = Array.from(e.target.files ?? []);
    if (files.length > 0) {
      onFilesSelected(files);
    }
    // Reset so the same file can be re-selected
    e.target.value = "";
  }

  function handlePhotoChange(e: ChangeEvent<HTMLInputElement>) {
    const files = nameCapturedPhotos(Array.from(e.target.files ?? []));
    if (files.length > 0) {
      onFilesSelected(files);
    }
    e.target.value = "";
  }

  return {
    connectOffReason:
      stoppedPlan &&
      startsWhen("Services can be connected", stoppedPlan, orgName),
    fileInputRef,
    cameraInputRef,
    openModal,
    showWorkspaceOption,
    showCameraOption,
    openFilePicker,
    openCamera,
    handleFileChange,
    handlePhotoChange,
  };
}
