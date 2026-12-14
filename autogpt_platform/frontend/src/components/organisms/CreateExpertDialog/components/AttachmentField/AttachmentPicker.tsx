"use client";

import { Button } from "@/components/atoms/Button/Button";
import { UploadSkillButton } from "@/components/contextual/SkillsPanel/components/UploadSkillButton/UploadSkillButton";
import { SearchInput } from "@/components/molecules/SearchInput/SearchInput";
import { isKey } from "@/lib/keyboard";
import { ArrowLeft02Icon } from "@hugeicons/core-free-icons";
import type { Dispatch, KeyboardEvent, SetStateAction } from "react";
import type { AttachmentDraft, AttachmentScope } from "./helpers";
import { SearchResults } from "./SearchResults";
import { SelectedAttachments } from "./SelectedAttachments";
import { useAttachmentField } from "./useAttachmentField";

const COPY = {
  workflows: {
    label: "Workflows",
    searchPlaceholder: "Search marketplace and library workflows",
    noMatches: "No matching workflows.",
    nothingYet: "No workflows to choose from yet.",
  },
  skills: {
    label: "Skills",
    searchPlaceholder: "Search library and marketplace skills",
    noMatches: "No matching skills.",
    nothingYet: "No skills to choose from yet.",
  },
} as const;

interface Props {
  scope: AttachmentScope;
  attachments: AttachmentDraft[];
  setAttachments: Dispatch<SetStateAction<AttachmentDraft[]>>;
  otherCount: number;
  onBack: () => void;
}

export function AttachmentPicker({
  scope,
  attachments,
  setAttachments,
  otherCount,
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
          <UploadSkillButton onUploaded={field.addUploadedSkill} />
        ) : null}
      </div>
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
      />
    </div>
  );
}
