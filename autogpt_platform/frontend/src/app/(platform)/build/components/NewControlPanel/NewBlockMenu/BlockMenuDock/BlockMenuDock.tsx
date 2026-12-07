"use client";

import { ToyBrickIcon } from "@hugeicons/core-free-icons";
import { RightPanelHeader } from "@/components/layout/RightPanel/RightPanelHeader";
import { Key } from "@/services/storage/local-storage";
import { useControlPanelStore } from "../../../../stores/controlPanelStore";
import { BuilderDock } from "../../../BuilderDock/BuilderDock";
import { BlockMenuContent } from "../BlockMenuContent/BlockMenuContent";

const DEFAULT_WIDTH = 560;
const MIN_WIDTH = 400;
const MAX_WIDTH = 800;

// The block menu, docked on the left of the canvas and opened from the
// control strip's Blocks button.
export function BlockMenuDock() {
  const blockMenuOpen = useControlPanelStore((s) => s.blockMenuOpen);
  const forceOpenBlockMenu = useControlPanelStore((s) => s.forceOpenBlockMenu);
  const setBlockMenuOpen = useControlPanelStore((s) => s.setBlockMenuOpen);

  function handleClose() {
    // The tour holds the menu open while it points at it.
    if (!forceOpenBlockMenu) setBlockMenuOpen(false);
  }

  return (
    <BuilderDock
      panel="blockMenu"
      side="left"
      open={forceOpenBlockMenu || blockMenuOpen}
      label="Blocks"
      data-id="blocks-control-popover-content"
      storageKey={Key.BUILDER_BLOCK_MENU_WIDTH}
      defaultWidth={DEFAULT_WIDTH}
      minWidth={MIN_WIDTH}
      maxWidth={MAX_WIDTH}
      onClose={handleClose}
      header={
        <RightPanelHeader
          title="Blocks"
          icon={ToyBrickIcon}
          closeLabel="Close blocks"
          onClose={handleClose}
        />
      }
    >
      <BlockMenuContent />
    </BuilderDock>
  );
}
