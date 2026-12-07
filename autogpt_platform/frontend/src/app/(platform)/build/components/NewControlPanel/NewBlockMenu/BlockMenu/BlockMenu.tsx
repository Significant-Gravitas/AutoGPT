import { useControlPanelStore } from "@/app/(platform)/build/stores/controlPanelStore";
import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from "@/components/atoms/Tooltip/BaseTooltip";
import { ControlPanelButton } from "../../ControlPanelButton";
import { ToyBrickIcon } from "@hugeicons/core-free-icons";
import { Icon } from "@/components/atoms/Icon/Icon";

// The control strip's Blocks button: opens and closes the block menu docked
// on the left of the canvas (BlockMenuDock).
export function BlockMenu() {
  const blockMenuOpen = useControlPanelStore((s) => s.blockMenuOpen);
  const forceOpenBlockMenu = useControlPanelStore((s) => s.forceOpenBlockMenu);
  const setBlockMenuOpen = useControlPanelStore((s) => s.setBlockMenuOpen);
  const isOpen = forceOpenBlockMenu || blockMenuOpen;

  function handleClick() {
    // The tour holds the menu open while it points at it.
    if (forceOpenBlockMenu) return;
    setBlockMenuOpen(!blockMenuOpen);
  }

  return (
    <Tooltip delayDuration={100}>
      <TooltipTrigger asChild>
        <ControlPanelButton
          aria-label="Blocks"
          aria-expanded={isOpen}
          data-id="blocks-control-popover-trigger"
          data-testid="blocks-control-blocks-button"
          selected={isOpen}
          onClick={handleClick}
          className="rounded-none"
        >
          <Icon icon={ToyBrickIcon} className="size-5" aria-hidden />
        </ControlPanelButton>
      </TooltipTrigger>
      <TooltipContent side="right">Blocks</TooltipContent>
    </Tooltip>
  );
}
