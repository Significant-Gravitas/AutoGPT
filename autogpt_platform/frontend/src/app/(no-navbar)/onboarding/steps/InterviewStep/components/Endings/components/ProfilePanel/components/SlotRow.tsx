"use client";

import { Text } from "@/components/atoms/Text/Text";
import { cn } from "@/lib/utils";
import type { ReactNode } from "react";
import type { ProfileRow } from "../../../helpers";

interface Props {
  slot: ProfileRow;
  // New or changed since the read before.
  isChanged?: boolean;
  // In place of the value, while it is edited.
  field?: ReactNode;
  action?: ReactNode;
  // Beside the label: the row was changed on the card.
  mark?: ReactNode;
  // An empty row shows only its label, saying "Not yet" to screen readers
  // alone.
  isEmptyQuiet?: boolean;
}

// One of the panel's five slots: its label, and its value or "Not yet".
export function SlotRow({
  slot,
  isChanged = false,
  field = null,
  action = null,
  mark = null,
  isEmptyQuiet = false,
}: Props) {
  return (
    <div
      data-changed={isChanged}
      className={cn(
        "-ml-3 flex flex-col gap-1 border-l-2 pl-2.5 motion-safe:transition-colors",
        isChanged ? "border-brand" : "border-transparent",
      )}
    >
      <dt className="flex items-center gap-2">
        <Text variant="small" tone="muted">
          {slot.label}
        </Text>
        {mark}
      </dt>
      <dd
        className={cn(
          "flex items-start justify-between gap-2",
          isEmptyQuiet && !slot.value && !field && !action && "sr-only",
        )}
      >
        {field ??
          (slot.value ? (
            <Text
              variant="body"
              weight="medium"
              className="min-w-0 break-words"
            >
              {slot.value}
            </Text>
          ) : (
            <Text variant="body" tone="muted">
              Not yet
            </Text>
          ))}
        {action}
      </dd>
    </div>
  );
}
