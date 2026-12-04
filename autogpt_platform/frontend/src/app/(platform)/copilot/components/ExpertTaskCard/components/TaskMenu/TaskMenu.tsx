import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuSub,
  DropdownMenuSubContent,
  DropdownMenuSubTrigger,
  DropdownMenuTrigger,
} from "@/components/molecules/DropdownMenu/DropdownMenu";
import { MoreHorizontalIcon } from "@hugeicons/core-free-icons";
import { ExpertAvatar } from "../../../ChatMessagesContainer/components/ExpertAvatar/ExpertAvatar";
import type { ExpertTaskPerson } from "../../helpers";

interface Props {
  teammates: ExpertTaskPerson[];
  onReassign?: (expertId: string) => void;
  onStopTracking?: () => void;
}

/** The quiet menu: hand the task to someone else, or stop tracking it. */
export function TaskMenu({ teammates, onReassign, onStopTracking }: Props) {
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
      <DropdownMenuContent align="end" className="min-w-56">
        {onReassign && teammates.length > 0 ? (
          <TeammateSubmenu teammates={teammates} onReassign={onReassign} />
        ) : null}
        {onStopTracking ? (
          <DropdownMenuItem onSelect={onStopTracking}>
            Stop tracking
          </DropdownMenuItem>
        ) : null}
      </DropdownMenuContent>
    </DropdownMenu>
  );
}

interface SubmenuProps {
  teammates: ExpertTaskPerson[];
  onReassign: (expertId: string) => void;
}

function TeammateSubmenu({ teammates, onReassign }: SubmenuProps) {
  return (
    <DropdownMenuSub>
      <DropdownMenuSubTrigger>Give it to someone else</DropdownMenuSubTrigger>
      <DropdownMenuSubContent className="min-w-60">
        {teammates.map((person) => (
          <DropdownMenuItem
            key={person.id}
            onSelect={() => onReassign(person.id)}
            aria-label={`Give it to ${person.name}, ${person.role}`}
            className="gap-2.5 py-2"
          >
            <ExpertAvatar
              name={person.name}
              avatarUrl={person.avatarUrl}
              color={person.color}
              size="sm"
            />
            <span className="flex min-w-0 flex-col">
              <Text
                as="span"
                variant="body"
                tone="primary"
                className="truncate"
              >
                {person.name}
              </Text>
              <Text as="span" variant="small" tone="muted" className="truncate">
                {person.role}
              </Text>
            </span>
          </DropdownMenuItem>
        ))}
      </DropdownMenuSubContent>
    </DropdownMenuSub>
  );
}
