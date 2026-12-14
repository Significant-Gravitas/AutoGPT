"use client";

import { Text } from "@/components/atoms/Text/Text";
import { isHitSelected } from "./helpers";
import { ResultRow } from "./ResultRow";
import type { useAttachmentField } from "./useAttachmentField";

interface Props {
  field: ReturnType<typeof useAttachmentField>;
  emptyResultsHint: string;
}

export function SearchResults({ field, emptyResultsHint }: Props) {
  if (field.hits.length === 0) {
    // Nothing typed and nothing to suggest leaves just the search box.
    if (field.isSearching || !field.hasQuery) return null;
    return (
      <Text variant="small" tone="muted">
        {emptyResultsHint}
      </Text>
    );
  }

  return (
    <ul
      aria-label="Search results"
      className="divide-y divide-separator overflow-hidden rounded-xl border border-border-base bg-canvas"
    >
      {field.hits.map((hit) => (
        <ResultRow
          key={hit.key}
          hit={hit}
          selected={isHitSelected(field.attachments, hit)}
          atCap={field.atCap}
          isPending={field.pendingKey === hit.key}
          onAdd={() => field.addHit(hit)}
        />
      ))}
    </ul>
  );
}
