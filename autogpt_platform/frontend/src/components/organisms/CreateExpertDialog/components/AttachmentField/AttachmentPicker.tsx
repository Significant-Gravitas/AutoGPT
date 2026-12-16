"use client";

import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { UploadSkillButton } from "@/components/contextual/SkillsPanel/components/UploadSkillButton/UploadSkillButton";
import { SearchInput } from "@/components/molecules/SearchInput/SearchInput";
import { isKey } from "@/lib/keyboard";
import { ArrowLeft02Icon } from "@hugeicons/core-free-icons";
import type { Dispatch, KeyboardEvent, SetStateAction } from "react";
import {
  MAX_ATTACHMENTS,
  type AttachmentDraft,
  type AttachmentScope,
} from "./helpers";
import { SearchResults } from "./SearchResults";
import { SelectedAttachments } from "./SelectedAttachments";
import { useAttachmentField } from "./useAttachmentField";

const COPY = {
  workflows: {
    label: "Workflows",
    searchPlaceholder: "Search marketplace and library workflows",
    noMatches: "No matching workflows.",
    nothingYet: "No workflows to choose from yet.",
    failedContext: "workflows",
    failedHint: "We could not load workflows to choose from.",
    partlyFailedHint: "Some workflows could not be loaded.",
  },
  skills: {
    label: "Skills",
    searchPlaceholder: "Search library and marketplace skills",
    noMatches: "No matching skills.",
    nothingYet: "No skills to choose from yet. Upload one to add it.",
    failedContext: "skills",
    failedHint: "We could not load skills to choose from.",
    partlyFailedHint: "Some skills could not be loaded.",
  },
} as const;

interface Props {
  scope: AttachmentScope;
  attachments: AttachmentDraft[];
  setAttachments: Dispatch<SetStateAction<AttachmentDraft[]>>;
  otherCount: number;
  onUploadStart: () => void;
  onUploadSettled: () => void;
  onBack: () => void;
}

export function AttachmentPicker({
  scope,
  attachments,
  setAttachments,
  otherCount,
  onUploadStart,
  onUploadSettled,
  onBack,
}: Props) {
  const copy = COPY[scope];
  const field = useAttachmentField({
    scope,
    attachments,
    setAttachments,
    otherCount,
  });

  // Enter in the search box searches; it must not submit the form around it.
  function keepEnterInSearch(event: KeyboardEvent<HTMLDivElement>) {
    if (isKey(event, "Enter") && event.target instanceof HTMLInputElement) {
      event.preventDefault();
    }
  }

  return (
    <div
      role="group"
      aria-label={copy.label}
      className="flex flex-col gap-3"
      onKeyDown={keepEnterInSearch}
    >
      <div className="flex items-center justify-between gap-2">
        <Button
          type="button"
          variant="secondary"
          size="small"
          leadingIcon={ArrowLeft02Icon}
          onClick={onBack}
          data-stage-focus={scope}
        >
          Back
        </Button>
        {scope === "skills" ? (
          <UploadSkillButton
            onUploaded={field.addUploadedSkill}
            onStart={onUploadStart}
            onSettled={onUploadSettled}
            disabled={field.atCap}
          />
        ) : null}
      </div>
      {scope === "skills" && field.atCap ? (
        <Text variant="small" tone="muted">
          {MAX_ATTACHMENTS} is the most you can add. Take one off to upload
          another.
        </Text>
      ) : null}
      <SearchInput
        size="small"
        value={field.searchQuery}
        onChange={field.setSearchQuery}
        placeholder={copy.searchPlaceholder}
        loading={field.isSearching}
      />
      <SelectedAttachments
        attachments={attachments}
        onRemove={field.removeAttachment}
      />
      <SearchResults
        field={field}
        emptyHint={field.hasQuery ? copy.noMatches : copy.nothingYet}
        failedContext={copy.failedContext}
        failedHint={
          field.hits.length > 0 ? copy.partlyFailedHint : copy.failedHint
        }
      />
    </div>
  );
}
