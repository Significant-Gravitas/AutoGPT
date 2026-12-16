"use client";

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
  onStart?: () => void;
  onSettled?: () => void;
  disabled?: boolean;
}

export function UploadSkillButton({
  onUploaded,
  onStart,
  onSettled,
  disabled,
}: Props) {
  const { fileInputRef, isUploading, openFilePicker, handleFileChange } =
    useUploadSkillButton({ onUploaded, onStart, onSettled });

  return (
    <>
      <input
        ref={fileInputRef}
        type="file"
        accept=".md,.markdown,text/markdown,.zip,application/zip"
        className="hidden"
        disabled={disabled}
        onChange={handleFileChange}
        data-testid="skill-upload-input"
      />
      <Tooltip>
        <TooltipTrigger asChild>
          <Button
            type="button"
            variant="secondary"
            size="small"
            onClick={openFilePicker}
            loading={isUploading}
            disabled={disabled}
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
