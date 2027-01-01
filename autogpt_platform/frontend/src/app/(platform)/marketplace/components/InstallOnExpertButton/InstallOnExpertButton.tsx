"use client";

import { ReadOnlyReasonTooltip } from "@/app/(platform)/library/agents/[id]/components/NewAgentLibraryView/components/ReadOnlyReasonTooltip";
import { useOrgWork } from "@/services/org-team/useOrgWork";
import { Button } from "@/components/atoms/Button/Button";
import { InstallWorkflowPicker } from "@/components/molecules/InstallWorkflowPicker/InstallWorkflowPicker";
import { useInstallOnExpertButton } from "./useInstallOnExpertButton";

interface Props {
  storeListingVersionId: string;
}

export function InstallOnExpertButton({ storeListingVersionId }: Props) {
  const { canInstall, pickerOpen, openPicker, closePicker } =
    useInstallOnExpertButton();
  const { offReason } = useOrgWork();

  if (!canInstall) return null;

  return (
    <>
      <ReadOnlyReasonTooltip reason={offReason}>
        <Button
          variant="secondary"
          disabled={offReason !== null}
          onClick={openPicker}
        >
          Install on Expert…
        </Button>
      </ReadOnlyReasonTooltip>
      <InstallWorkflowPicker
        mode="pick-expert"
        storeListingVersionId={storeListingVersionId}
        open={pickerOpen}
        onClose={closePicker}
      />
    </>
  );
}
