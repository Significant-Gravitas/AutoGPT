import { Button } from "@/components/atoms/Button/Button";
import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from "@/components/atoms/Tooltip/BaseTooltip";
import { WaitingDot } from "@/components/layout/Navbar/components/OrganizationSwitcher/components/WaitingDot";
import { PencilEdit02Icon } from "@hugeicons/core-free-icons";

interface Props {
  /** Something was typed and isn't saved, and the panel is away. */
  isWaiting: boolean;
  onClick: () => void;
}

const WAITING = "Edit Soul. Your changes aren't saved yet.";

export function EditSoulButton({ isWaiting, onClick }: Props) {
  const button = (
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
          <WaitingDot className="top-0 right-1 ring-canvas" />
        </span>
      </TooltipTrigger>
      <TooltipContent>{WAITING}</TooltipContent>
    </Tooltip>
  );
}
