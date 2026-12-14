"use client";

import { Text } from "@/components/atoms/Text/Text";
import { scrollbarStyles } from "@/components/styles/scrollbars";
import { cn } from "@/lib/utils";
import { isHitSelected } from "./helpers";
import { ResultRow } from "./ResultRow";
import type { useAttachmentField } from "./useAttachmentField";

interface Props {
  field: ReturnType<typeof useAttachmentField>;
  emptyHint: string;
}

// One fixed height whatever it holds, so the dialog keeps still while the
// list changes under a search.
export function SearchResults({ field, emptyHint }: Props) {
  if (field.hits.length === 0) {
    return (
      <div className="grid h-72 place-items-center rounded-xl border border-border-base bg-canvas px-4">
        {field.isSearching ? null : (
          <Text variant="small" tone="muted" align="center">
            {emptyHint}
          </Text>
        )}
      </div>
    );
  }

  return (
    <ul
      aria-label="Search results"
      className={cn(
        "h-72 divide-y divide-separator overflow-y-auto rounded-xl border border-border-base bg-canvas",
        scrollbarStyles,
      )}
    >
      {field.hits.map((hit) => (
        <ResultRow
          key={hit.key}
          hit={hit}
          selected={isHitSelected(field.attachments, hit)}
          atCap={field.atCap}
          isPending={field.pendingKeys.includes(hit.key)}
          onToggle={() => field.toggleHit(hit)}
        />
      ))}
    </ul>
  );
}
