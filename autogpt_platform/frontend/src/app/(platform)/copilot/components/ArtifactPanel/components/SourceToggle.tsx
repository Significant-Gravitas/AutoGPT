"use client";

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
          "h-7 rounded-lg [&>button]:flex [&>button]:h-full [&>button]:items-center [&>button]:rounded-md [&>button]:py-0",
      )}
    >
      <button
        type="button"
        aria-pressed={!isSourceView}
        className={cn(
          "rounded px-2 py-1 transition-colors",
          !isSourceView
            ? "bg-surface text-foreground-strong shadow-sm"
            : "text-foreground-tertiary hover:text-foreground-body",
        )}
        onClick={() => onToggle(false)}
      >
        Preview
      </button>
      <button
        type="button"
        aria-pressed={isSourceView}
        className={cn(
          "rounded px-2 py-1 transition-colors",
          isSourceView
            ? "bg-surface text-foreground-strong shadow-sm"
            : "text-foreground-tertiary hover:text-foreground-body",
        )}
        onClick={() => onToggle(true)}
      >
        Source
      </button>
    </div>
  );
}
