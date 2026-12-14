"use client";

import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import { FlowIcon, SparklesIcon, Tick02Icon } from "@hugeicons/core-free-icons";
import { MAX_ATTACHMENTS, type SearchHit } from "./helpers";

interface Props {
  hit: SearchHit;
  selected: boolean;
  atCap: boolean;
  isPending: boolean;
  onAdd: () => void;
}

export function ResultRow({ hit, selected, atCap, isPending, onAdd }: Props) {
  return (
    <li className="flex items-center gap-3 px-3 py-2">
      <span
        aria-hidden
        className="grid size-8 shrink-0 place-items-center rounded-lg border border-border-base bg-surface-muted"
      >
        <Icon
          icon={hit.kind === "skill" ? SparklesIcon : FlowIcon}
          size={16}
          tone="muted"
        />
      </span>

      <div className="min-w-0 flex-1">
        <Text variant="body" weight="medium" className="truncate">
          {hit.name}
        </Text>
        <Text variant="small" tone="muted" className="truncate">
          {hit.subtitle}
        </Text>
      </div>

      <Button
        type="button"
        variant={selected ? "ghost" : "secondary"}
        size="small"
        disabled={selected || atCap}
        loading={isPending}
        leadingIcon={selected ? Tick02Icon : undefined}
        aria-label={`${selected ? "Added" : "Add"} ${hit.name}`}
        onClick={onAdd}
        className="shrink-0"
      >
        {selected ? "Added" : atCap ? `${MAX_ATTACHMENTS} max` : "Add"}
      </Button>
    </li>
  );
}
