import { Button } from "@/components/atoms/Button/Button";
import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from "@/components/atoms/Tooltip/BaseTooltip";
import { WaitingDot } from "@/components/layout/Navbar/components/OrganizationSwitcher/components/WaitingDot";
import { cn } from "@/lib/utils";
import { PencilEdit02Icon } from "@hugeicons/core-free-icons";
import type { MouseEvent } from "react";

interface Props {
  /** Something was typed and isn't saved, and the panel is away. */
  isWaiting: boolean;
  /** Only the pencil, over a card's cover. */
  isOnCard?: boolean;
  onClick: (event: MouseEvent) => void;
}

const WAITING = "Edit Soul. Your changes aren't saved yet.";

export function EditSoulButton({ isWaiting, isOnCard, onClick }: Props) {
  const button = isOnCard ? (
    <Button
      variant="secondary"
      size="icon-sm"
      shape="soft"
      leadingIcon={PencilEdit02Icon}
      aria-label={isWaiting ? WAITING : "Edit Soul"}
      onClick={onClick}
    />
  ) : (
    <Button
      variant="secondary"
      size="small"
      leadingIcon={PencilEdit02Icon}
      aria-label={isWaiting ? WAITING : undefined}
      onClick={onClick}
    >
      Edit Soul
    </Button>
  );
  if (!isWaiting) return button;
  return (
    <Tooltip>
      <TooltipTrigger asChild>
        <span className="relative inline-flex">
          {button}
          <WaitingDot
            className={cn(
              "top-0",
              isOnCard ? "-right-0.5 ring-surface" : "right-1 ring-canvas",
            )}
          />
        </span>
      </TooltipTrigger>
      <TooltipContent>{WAITING}</TooltipContent>
    </Tooltip>
  );
}
