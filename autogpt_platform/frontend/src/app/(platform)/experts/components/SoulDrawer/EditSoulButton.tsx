import { Button } from "@/components/atoms/Button/Button";
import {
  Tooltip,
  TooltipContent,
  TooltipPointerInputContext,
  TooltipTrigger,
} from "@/components/atoms/Tooltip/BaseTooltip";
import { WaitingDot } from "@/components/layout/Navbar/components/OrganizationSwitcher/components/WaitingDot";
import { PencilEdit02Icon } from "@hugeicons/core-free-icons";
import { type MouseEvent, useContext, useState } from "react";

interface Props {
  /** Something was typed and isn't saved, and the panel is away. */
  isWaiting: boolean;
  /** Only the pencil, over a card's cover. */
  isOnCard?: boolean;
  onClick: (event: MouseEvent) => void;
}

const WAITING = "Edit Soul. Your changes aren't saved yet.";

/** The same button whether text waits or not, so that pressing it doesn't take
 *  the keyboard's place away. */
export function EditSoulButton({ isWaiting, isOnCard, onClick }: Props) {
  const pointerInput = useContext(TooltipPointerInputContext);
  const [isHintOpen, setIsHintOpen] = useState(false);

  // A button that is only an icon shows its label by itself.
  if (isOnCard) {
    return (
      <span className="relative inline-flex">
        <Button
          variant="secondary"
          size="icon-sm"
          shape="soft"
          leadingIcon={PencilEdit02Icon}
          aria-label={isWaiting ? WAITING : "Edit Soul"}
          onClick={onClick}
        />
        {isWaiting ? (
          <WaitingDot className="top-0 -right-0.5 ring-surface" />
        ) : null}
      </span>
    );
  }
  return (
    <Tooltip open={isWaiting && isHintOpen} onOpenChange={setIsHintOpen}>
      <TooltipTrigger
        asChild
        onFocus={(event) => {
          // Handed back after a click, as the icon buttons do it.
          if (pointerInput?.current) event.preventDefault();
        }}
      >
        <span className="relative inline-flex">
          <Button
            variant="secondary"
            size="small"
            leadingIcon={PencilEdit02Icon}
            aria-label={isWaiting ? WAITING : undefined}
            onClick={onClick}
          >
            Edit Soul
          </Button>
          {isWaiting ? (
            <WaitingDot className="top-0 right-1 ring-canvas" />
          ) : null}
        </span>
      </TooltipTrigger>
      <TooltipContent>{WAITING}</TooltipContent>
    </Tooltip>
  );
}
