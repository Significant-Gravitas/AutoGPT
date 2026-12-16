"use client";

import type { ExpertAvatarRequestCategory } from "@/app/api/__generated__/models/expertAvatarRequestCategory";
import { Button } from "@/components/atoms/Button/Button";
import { cn } from "@/lib/utils";
import { RefreshIcon } from "@hugeicons/core-free-icons";
import { ExpertAvatar } from "../ExpertAvatar/ExpertAvatar";
import { ACCEPTED_AVATAR_TYPES } from "./helpers";
import { useExpertAvatarPicker } from "./useExpertAvatarPicker";

interface Props {
  name: string;
  category: ExpertAvatarRequestCategory;
  avatarUrl?: string | null;
  onPick: (url: string) => void;
}

export function ExpertAvatarPicker({ name, ...props }: Props) {
  const picker = useExpertAvatarPicker({ name, ...props });
  return <ExpertAvatarPickerView name={name} picker={picker} />;
}

interface ViewProps {
  name: string;
  picker: ReturnType<typeof useExpertAvatarPicker>;
  /** `inline` is a row for a form that reads `picker.selectedUrl` itself when
   *  it is submitted: a small avatar beside the actions, with no confirm
   *  button. */
  layout?: "card" | "inline";
}

/** The picker's controls for a caller that owns `useExpertAvatarPicker`. */
export function ExpertAvatarPickerView({
  name,
  picker,
  layout = "card",
}: ViewProps) {
  const isInline = layout === "inline";
  const avatar = (
    <ExpertAvatar
      name={name || "Your expert"}
      avatarUrl={picker.selectedUrl}
      size={isInline ? 72 : 144}
      className={cn("shrink-0", picker.isGenerating && "animate-pulse")}
    />
  );
  const status = (
    <>
      {picker.isGenerating && (
        <p
          role="status"
          data-slot="expert-avatar-picker-status"
          className="text-body leading-5 text-foreground-tertiary"
        >
          {isInline
            ? "Creating another avatar…"
            : "Creating another avatar. You can keep this one or upload a picture while you wait."}
        </p>
      )}
      {picker.error && (
        <p
          role="alert"
          data-slot="expert-avatar-picker-error"
          className="text-body leading-5 text-error"
        >
          {picker.error}
        </p>
      )}
    </>
  );
  const fileInput = (
    <input
      ref={picker.fileInputRef}
      type="file"
      disabled={picker.isUploading}
      accept={ACCEPTED_AVATAR_TYPES}
      aria-label="Upload avatar"
      data-slot="expert-avatar-picker-file-input"
      className="sr-only"
      tabIndex={-1}
      onChange={(event) => {
        const file = event.target.files?.[0];
        event.target.value = "";
        void picker.uploadFile(file);
      }}
    />
  );
  const uploadButton = (
    <Button
      type="button"
      variant="ghost"
      size="small"
      onClick={picker.openFilePicker}
      disabled={picker.isUploading}
      loading={isInline && picker.isUploading}
      data-slot="expert-avatar-picker-upload"
    >
      Upload a picture
    </Button>
  );
  const regenerateButton = (
    <Button
      type="button"
      variant="secondary"
      size="small"
      leadingIcon={RefreshIcon}
      onClick={picker.generate}
      loading={picker.isGenerating}
      disabled={picker.isBusy}
      data-slot="expert-avatar-picker-regenerate"
    >
      Regenerate
    </Button>
  );

  if (isInline) {
    return (
      <div
        data-slot="expert-avatar-picker"
        className="flex w-full items-center gap-4"
      >
        {avatar}
        <div className="flex min-w-0 flex-col gap-2">
          <div
            data-slot="expert-avatar-picker-actions"
            className="flex flex-wrap gap-2"
          >
            {regenerateButton}
            {uploadButton}
          </div>
          {status}
        </div>
        {fileInput}
      </div>
    );
  }

  return (
    <div
      data-slot="expert-avatar-picker"
      className="flex w-full flex-col items-center gap-4 rounded-2xl border border-border-base bg-canvas p-5"
    >
      {avatar}
      {status}
      {fileInput}
      <div
        data-slot="expert-avatar-picker-actions"
        className="flex w-full flex-wrap justify-end gap-2"
      >
        {uploadButton}
        {regenerateButton}
        <Button
          size="small"
          onClick={picker.confirm}
          disabled={picker.isUploading}
          data-slot="expert-avatar-picker-confirm"
        >
          Use this avatar
        </Button>
      </div>
    </div>
  );
}
