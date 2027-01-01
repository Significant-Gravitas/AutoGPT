"use client";

import { WorkButton } from "@/app/(platform)/components/PlanLine/WorkButton";
import { useOrgWork } from "@/services/org-team/useOrgWork";
import { Button } from "@/components/atoms/Button/Button";
import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from "@/components/atoms/Tooltip/BaseTooltip";
import { useUploadSkillButton } from "./useUploadSkillButton";
import { Upload03Icon } from "@hugeicons/core-free-icons";
import { Icon } from "@/components/atoms/Icon/Icon";

interface Props {
  onUploaded?: (name: string) => void;
}

export function UploadSkillButton({ onUploaded }: Props) {
  const { fileInputRef, isUploading, openFilePicker, handleFileChange } =
    useUploadSkillButton({ onUploaded });
  const { offReason } = useOrgWork();
  if (offReason) {
    return (
      <WorkButton
        offReason={offReason}
        variant="secondary"
        size="small"
        leadingIcon={Upload03Icon}
      >
        Upload skill
      </WorkButton>
    );
  }

  return (
    <>
      <input
        ref={fileInputRef}
        type="file"
        accept=".md,.markdown,text/markdown,.zip,application/zip"
        className="hidden"
        onChange={handleFileChange}
        data-testid="skill-upload-input"
      />
      <Tooltip>
        <TooltipTrigger asChild>
          <Button
            variant="secondary"
            size="small"
            onClick={openFilePicker}
            loading={isUploading}
            data-testid="skill-upload-button"
          >
            <Icon icon={Upload03Icon} className="mr-1 h-4 w-4" />
            Upload skill
          </Button>
        </TooltipTrigger>
        <TooltipContent side="bottom">
          Import a SKILL.md, or a zipped skill package
        </TooltipContent>
      </Tooltip>
    </>
  );
}
