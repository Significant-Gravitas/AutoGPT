"use client";

import { Icon } from "@/components/atoms/Icon/Icon";
import { cn } from "@/lib/utils";
import { FILE_KIND_FILTERS, type FileKindFilterValue } from "../helpers";

interface Props {
  value: FileKindFilterValue;
  onChange: (value: FileKindFilterValue) => void;
}

/** Narrows the panel's file lists to one kind of file. */
export function FileKindFilter({ value, onChange }: Props) {
  return (
    <div
      role="group"
      aria-label="Filter files"
      className="flex flex-wrap items-center gap-1.5"
    >
      {FILE_KIND_FILTERS.map((option) => {
        const selected = option.value === value;
        return (
          <button
            key={option.value}
            type="button"
            aria-pressed={selected}
            onClick={() => onChange(option.value)}
            className={cn(
              "flex h-7 items-center gap-1.5 rounded-md px-2.5 text-body-sm font-medium transition-colors duration-fast ease-out focus-visible:ring-2 focus-visible:ring-focus focus-visible:outline-none",
              selected
                ? "bg-surface-inverse text-foreground-inverse"
                : "bg-shell-active text-foreground-body hover:text-foreground-strong",
            )}
          >
            <Icon icon={option.icon} size={14} />
            {option.label}
          </button>
        );
      })}
    </div>
  );
}
