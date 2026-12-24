"use client";

import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
} from "@/components/molecules/DropdownMenu/DropdownMenu";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { cn } from "@/lib/utils";
import { ArrowDown01Icon } from "@hugeicons/core-free-icons";
import { Icon } from "@/components/atoms/Icon/Icon";
import { CHIP_CLASS } from "../helpers";
import { ExpertAvatar } from "../../ChatMessagesContainer/components/ExpertAvatar/ExpertAvatar";

export interface RecipientOption {
  id: string | null;
  name: string;
  avatarUrl: string | null;
  color?: string | null;
}

interface Props {
  recipient: RecipientOption;
  options: RecipientOption[];
  onSelect: (id: string | null) => void;
  /** True while the expert list is still loading behind a `?expertId=` deep
   * link — showing the Otto fallback there would name the wrong
   * recipient. */
  isLoading?: boolean;
  /** The recipient is settled: a chat with them is being created. */
  isDisabled?: boolean;
}

export function RecipientChip({
  recipient,
  options,
  onSelect,
  isLoading,
  isDisabled,
}: Props) {
  if (isLoading) {
    return (
      <div role="status" aria-label="Loading recipient" className={CHIP_CLASS}>
        <Skeleton className="h-6 w-6 rounded-full" />
        <Skeleton className="h-3 w-16" />
      </div>
    );
  }

  return (
    <DropdownMenu>
      <DropdownMenuTrigger asChild>
        <button
          type="button"
          disabled={isDisabled}
          aria-label={`Sending to ${recipient.name} — change recipient`}
          className={cn(
            CHIP_CLASS,
            "group transition-colors hover:bg-canvas disabled:pointer-events-none",
          )}
        >
          <RecipientAvatar option={recipient} />
          {recipient.name}
          <Icon
            icon={ArrowDown01Icon}
            tone="secondary"
            motion="transform"
            className="size-3.5 group-data-[state=open]:rotate-180"
          />
        </button>
      </DropdownMenuTrigger>
      <DropdownMenuContent align="start">
        {options.map((option) => (
          <DropdownMenuItem
            key={option.id ?? "autopilot"}
            onClick={() => onSelect(option.id)}
            className={cn(
              "gap-2",
              option.id === recipient.id && "bg-surface-hover",
            )}
          >
            <RecipientAvatar option={option} />
            {option.name}
          </DropdownMenuItem>
        ))}
      </DropdownMenuContent>
    </DropdownMenu>
  );
}

// The same face the expert wears in the thread: Otto's own avatar for
// the null recipient, the generated one for experts without an upload.
function RecipientAvatar({ option }: { option: RecipientOption }) {
  return (
    <ExpertAvatar
      name={option.name}
      avatarUrl={option.avatarUrl}
      color={option.color}
      isAutopilot={option.id === null}
      size="sm"
    />
  );
}
