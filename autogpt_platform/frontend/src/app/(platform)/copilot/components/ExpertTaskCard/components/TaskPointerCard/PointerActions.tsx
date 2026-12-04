import { Button } from "@/components/atoms/Button/Button";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuTrigger,
} from "@/components/molecules/DropdownMenu/DropdownMenu";
import type { ExpertTaskPerson } from "../../helpers";
import { TeammateItems } from "../TeammateItems/TeammateItems";

interface Props {
  expertName: string;
  chatHref?: string;
  showQuietActions: boolean;
  teammates: ExpertTaskPerson[];
  onOpenChat?: () => void;
  onReassign?: (expertId: string) => void;
  onStopTracking?: () => void;
}

export function PointerActions({
  expertName,
  chatHref,
  showQuietActions,
  teammates,
  onOpenChat,
  onReassign,
  onStopTracking,
}: Props) {
  const openLabel = `Open ${expertName}'s chat`;
  return (
    <div className="flex flex-wrap items-center gap-x-1 gap-y-1.5">
      {chatHref ? (
        <Button
          as="NextLink"
          href={chatHref}
          variant="secondary"
          size="small"
          onClick={onOpenChat}
        >
          {openLabel}
        </Button>
      ) : (
        <Button variant="secondary" size="small" onClick={onOpenChat}>
          {openLabel}
        </Button>
      )}
      {showQuietActions && onReassign && teammates.length > 0 ? (
        <DropdownMenu>
          <DropdownMenuTrigger asChild>
            <Button variant="ghost" size="small" tone="quiet">
              Give it to someone else
            </Button>
          </DropdownMenuTrigger>
          <DropdownMenuContent align="start" className="min-w-60">
            <TeammateItems teammates={teammates} onReassign={onReassign} />
          </DropdownMenuContent>
        </DropdownMenu>
      ) : null}
      {showQuietActions && onStopTracking ? (
        <Button
          variant="ghost"
          size="small"
          tone="quiet"
          onClick={onStopTracking}
        >
          Stop tracking
        </Button>
      ) : null}
    </div>
  );
}
