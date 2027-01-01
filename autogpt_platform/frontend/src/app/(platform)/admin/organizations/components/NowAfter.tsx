import { Text } from "@/components/atoms/Text/Text";
import { cn } from "@/lib/utils";
import type { ReactNode } from "react";

const COLUMNS =
  "grid grid-cols-[3.75rem_1fr_1.2fr] gap-2 md:grid-cols-[5rem_1fr_1.25fr] md:gap-3";

// Yellow for a change that takes something away, green for one that adds.
const TINTS = {
  less: "bg-warning-surface",
  more: "bg-success-surface",
} as const;

export type ChangeKind = keyof typeof TINTS;

export function NowAfterHeader() {
  return (
    <div className={cn(COLUMNS, "border-b border-separator pb-2")}>
      <span />
      <Text variant="small" as="span" weight="medium" tone="muted">
        Now
      </Text>
      <Text variant="small" as="span" weight="medium">
        After
      </Text>
    </div>
  );
}

interface RowProps {
  label: string;
  now: string;
  /** Under what is there now. */
  note?: string;
  change?: ChangeKind;
  children: ReactNode;
}

export function NowAfterRow({ label, now, note, change, children }: RowProps) {
  return (
    <div
      role="group"
      aria-label={label}
      className={cn("-mx-2 rounded-lg px-2", change && TINTS[change])}
    >
      <div className={cn(COLUMNS, "items-center py-2.5")}>
        <Text variant="small" as="span" tone="muted">
          {label}
        </Text>
        <div className="flex min-w-0 flex-col">
          <Text variant="body" as="span" tone="secondary">
            {now}
          </Text>
          {note ? (
            <Text variant="small" as="span" tone="muted">
              {note}
            </Text>
          ) : null}
        </div>
        <div className="min-w-0">{children}</div>
      </div>
    </div>
  );
}
