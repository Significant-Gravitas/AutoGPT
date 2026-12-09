"use client";

import { SourceCodeIcon, ViewIcon } from "@hugeicons/core-free-icons";
import { Icon } from "@/components/atoms/Icon/Icon";
import { cn } from "@/lib/utils";

interface Props {
  isSourceView: boolean;
  onToggle: (isSource: boolean) => void;
  /** As tall as the icon buttons of a toolbar it sits in. */
  compact?: boolean;
}

export function SourceToggle({
  isSourceView,
  onToggle,
  compact = false,
}: Props) {
  return (
    <div
      className={cn(
        "flex items-center rounded-md border border-border-base bg-surface-muted p-0.5 text-caption font-medium",
        compact &&
          "h-7 rounded-lg [&>button]:h-full [&>button]:rounded-md [&>button]:py-0",
      )}
    >
      <button
        type="button"
        aria-pressed={!isSourceView}
        className={cn(
          "flex items-center gap-1 rounded px-2 py-1 transition-colors",
          !isSourceView
            ? "bg-surface text-foreground-strong shadow-sm"
            : "text-foreground-tertiary hover:text-foreground-body",
        )}
        onClick={() => onToggle(false)}
      >
        <Icon icon={ViewIcon} size={14} />
        Preview
      </button>
      <button
        type="button"
        aria-pressed={isSourceView}
        className={cn(
          "flex items-center gap-1 rounded px-2 py-1 transition-colors",
          isSourceView
            ? "bg-surface text-foreground-strong shadow-sm"
            : "text-foreground-tertiary hover:text-foreground-body",
        )}
        onClick={() => onToggle(true)}
      >
        <Icon icon={SourceCodeIcon} size={14} />
        Source
      </button>
    </div>
  );
}
