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
  // Secondary read-only content shown under the value (e.g. inbox-detected tools).
  extra?: ReactNode;
}

// One of the panel's five slots: its label, and its value or "Not yet".
export function SlotRow({
  slot,
  isChanged = false,
  field = null,
  action = null,
  extra = null,
}: Props) {
  return (
    <div
      data-changed={isChanged}
      className={cn(
        "-ml-3 flex flex-col gap-1 border-l-2 pl-2.5 motion-safe:transition-colors",
        isChanged ? "border-brand" : "border-transparent",
      )}
    >
      <dt>
        <Text variant="small" tone="muted">
          {slot.label}
        </Text>
      </dt>
      <dd className="flex items-start justify-between gap-2">
        <div className="flex min-w-0 flex-1 flex-col gap-1">
          {field ??
            (slot.value ? (
              <Text
                variant="body"
                weight="medium"
                className="min-w-0 break-words"
              >
                {slot.value}
              </Text>
            ) : !extra ? (
              <Text variant="body" tone="muted">
                Not yet
              </Text>
            ) : null)}
          {extra}
        </div>
        {action}
      </dd>
    </div>
  );
}
