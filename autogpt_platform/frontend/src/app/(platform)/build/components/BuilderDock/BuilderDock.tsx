"use client";

import type { ReactNode, Ref } from "react";
import { DockedPanel } from "@/components/layout/RightPanel/DockedPanel";
import type { Key } from "@/services/storage/local-storage";
import type { BuilderDockPanel } from "../../stores/builderDockStore";
import { useBuilderDock } from "./useBuilderDock";

interface Props {
  panel: BuilderDockPanel;
  open: boolean;
  side: "left" | "right";
  label: string;
  header: ReactNode;
  storageKey: Key;
  defaultWidth: number;
  minWidth: number;
  maxWidth: number;
  /** Closes the panel: from Escape, or to make room for the other panel. */
  onClose: () => void;
  panelRef?: Ref<HTMLDivElement>;
  children: ReactNode;
}

// A panel docked beside the flow canvas. Its width lives here, not in the
// caller, so a drag re-renders the panel's frame but not its content. The
// width it renders at is fitted with the other panel's (useBuilderDock), so
// the canvas between them never drops below BUILDER_CANVAS_MIN_WIDTH.
export function BuilderDock({
  panel,
  open,
  storageKey,
  defaultWidth,
  minWidth,
  maxWidth,
  onClose,
  children,
  ...rest
}: Props) {
  const { width, setWidth, reservedWidth } = useBuilderDock({
    panel,
    open,
    storageKey,
    defaultWidth,
    minWidth,
    maxWidth,
    onClose,
  });

  return (
    <DockedPanel
      {...rest}
      open={open}
      width={width}
      onWidthChange={setWidth}
      minWidth={minWidth}
      maxWidth={maxWidth}
      reservedWidth={reservedWidth}
      onEscape={onClose}
    >
      {children}
    </DockedPanel>
  );
}
