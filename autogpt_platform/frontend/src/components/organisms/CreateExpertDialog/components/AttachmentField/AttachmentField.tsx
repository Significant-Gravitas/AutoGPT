"use client";

import { Text } from "@/components/atoms/Text/Text";
import { SearchInput } from "@/components/molecules/SearchInput/SearchInput";
import { isKey } from "@/lib/keyboard";
import type { Dispatch, KeyboardEvent, SetStateAction } from "react";
import type { AttachmentDraft, AttachmentScope } from "./helpers";
import { SearchResults } from "./SearchResults";
import { SelectedAttachments } from "./SelectedAttachments";
import { useAttachmentField } from "./useAttachmentField";

interface Props {
  scope: AttachmentScope;
  label: string;
  searchPlaceholder: string;
  emptyResultsHint: string;
  attachments: AttachmentDraft[];
  setAttachments: Dispatch<SetStateAction<AttachmentDraft[]>>;
  otherCount: number;
}

export function AttachmentField({
  scope,
  label,
  searchPlaceholder,
  emptyResultsHint,
  attachments,
  setAttachments,
  otherCount,
}: Props) {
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
      aria-label={label}
      className="flex flex-col gap-2"
      onKeyDown={keepEnterInSearch}
    >
      <Text variant="large" weight="medium" as="span">
        {label}
      </Text>
      <SelectedAttachments
        attachments={attachments}
        onRemove={field.removeAttachment}
      />
      <SearchInput
        size="small"
        value={field.searchQuery}
        onChange={field.setSearchQuery}
        placeholder={searchPlaceholder}
        loading={field.isSearching}
      />
      <SearchResults field={field} emptyResultsHint={emptyResultsHint} />
    </div>
  );
}
