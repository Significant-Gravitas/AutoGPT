"use client";

import { Icon } from "@/components/atoms/Icon/Icon";
import { LoadingSpinner } from "@/components/atoms/LoadingSpinner/LoadingSpinner";
import { Text } from "@/components/atoms/Text/Text";
import { cn } from "@/lib/utils";
import { Tick02Icon } from "@hugeicons/core-free-icons";
import { KIND_LOOK } from "./AttachmentTile";
import { MAX_ATTACHMENTS, type SearchHit } from "./helpers";

interface Props {
  hit: SearchHit;
  selected: boolean;
  atCap: boolean;
  isPending: boolean;
  onToggle: () => void;
}

export function ResultRow({
  hit,
  selected,
  atCap,
  isPending,
  onToggle,
}: Props) {
  const look = KIND_LOOK[hit.kind];
  const isFull = atCap && !selected;

  return (
    <li>
      <button
        type="button"
        role="checkbox"
        aria-checked={selected}
        aria-label={hit.name}
        aria-busy={isPending}
        disabled={isFull || isPending}
        onClick={onToggle}
        className="flex w-full items-center gap-3 px-3 py-2 text-left transition-colors duration-fast outline-none hover:bg-surface-hover focus-visible:bg-surface-hover focus-visible:ring-2 focus-visible:ring-focus focus-visible:ring-inset disabled:cursor-not-allowed disabled:opacity-60"
      >
        <span
          aria-hidden
          className={cn(
            "grid size-8 shrink-0 place-items-center rounded-lg",
            look.tile,
          )}
        >
          <Icon icon={look.icon} size={16} />
        </span>

        <span className="min-w-0 flex-1">
          <Text
            variant="body"
            weight="medium"
            as="span"
            className="block truncate"
          >
            {hit.name}
          </Text>
          <Text
            variant="small"
            tone="muted"
            as="span"
            className="block truncate"
          >
            {isFull
              ? `${MAX_ATTACHMENTS} is the most you can add`
              : hit.subtitle}
          </Text>
        </span>

        {isPending ? (
          <LoadingSpinner size="small" tone="muted" className="shrink-0" />
        ) : (
          <span
            aria-hidden
            className={cn(
              "grid size-5 shrink-0 place-items-center rounded-full border transition-colors duration-fast",
              selected
                ? "border-action bg-action text-action-foreground"
                : "border-border-strong bg-surface",
            )}
          >
            {selected ? <Icon icon={Tick02Icon} size={12} /> : null}
          </span>
        )}
      </button>
    </li>
  );
}
