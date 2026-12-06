import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuGroup,
  DropdownMenuItem,
  DropdownMenuLabel,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "@/components/molecules/DropdownMenu/DropdownMenu";
import { MoreHorizontalIcon } from "@hugeicons/core-free-icons";
import { useId } from "react";
import type { ExpertTaskPerson } from "../../helpers";
import { TeammateItems } from "../TeammateItems/TeammateItems";

interface Props {
  teammates: ExpertTaskPerson[];
  onReassign?: (expertId: string) => void;
  onStopTracking?: () => void;
}

/** The quiet menu: hand the task to someone else, or stop tracking it. One
 *  list, no submenu, so it opens whole over the card on a phone. */
export function TaskMenu({ teammates, onReassign, onStopTracking }: Props) {
  const labelId = useId();
  const canGive = Boolean(onReassign) && teammates.length > 0;
  return (
    <DropdownMenu>
      <DropdownMenuTrigger asChild>
        <Button
          variant="ghost"
          size="icon-sm"
          tone="quiet"
          aria-label="More for this task"
          className="-mt-1 -mr-1 shrink-0"
        >
          <Icon icon={MoreHorizontalIcon} size={18} />
        </Button>
      </DropdownMenuTrigger>
      <DropdownMenuContent
        align="end"
        collisionPadding={8}
        className="max-h-[min(24rem,70vh)] max-w-[calc(100vw-1rem)] min-w-60 overflow-y-auto"
      >
        {canGive && onReassign ? (
          <DropdownMenuGroup aria-labelledby={labelId}>
            <DropdownMenuLabel id={labelId}>Give it to</DropdownMenuLabel>
            <TeammateItems teammates={teammates} onReassign={onReassign} />
          </DropdownMenuGroup>
        ) : null}
        {canGive && onStopTracking ? <DropdownMenuSeparator /> : null}
        {onStopTracking ? (
          <DropdownMenuItem onSelect={onStopTracking}>
            Stop tracking
          </DropdownMenuItem>
        ) : null}
      </DropdownMenuContent>
    </DropdownMenu>
  );
}
