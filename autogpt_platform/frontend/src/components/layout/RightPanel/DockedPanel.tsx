"use client";

import { useId, type ReactNode, type Ref } from "react";
import { isLargeScreen, useBreakpoint } from "@/lib/hooks/useBreakpoint";
import { cn } from "@/lib/utils";
import { RightPanel } from "./RightPanel";
import { useCloseOnEscape } from "./useCloseOnEscape";

interface Props {
  open: boolean;
  side?: "left" | "right";
  /** The panel's accessible name. */
  label: string;
  /** Usually a RightPanelHeader: the title, actions and close button. */
  header: ReactNode;
  width: number;
  onWidthChange: (width: number) => void;
  minWidth: number;
  maxWidth: number;
  reservedWidth?: number;
  /** Render narrower than `width` when the row leaves less than
   *  `reservedWidth` beside it. */
  fitToRow?: boolean;
  /** Called on Escape while focus is inside the panel (and not in a field
   *  holding text). Without it Escape does nothing here. */
  onEscape?: () => void;
  /** The element around the header and content, e.g. to tell a click or a
   *  key press inside the panel from one outside it. */
  panelRef?: Ref<HTMLDivElement>;
  children: ReactNode;
}

// A docked panel with a header: on a large screen a RightPanel on the given
// side that pushes the main column and can be dragged wider; on a small one a
// card floating in the bottom corner, as these panels looked before.
export function DockedPanel({
  open,
  side = "right",
  label,
  header,
  width,
  onWidthChange,
  minWidth,
  maxWidth,
  reservedWidth,
  fitToRow,
  onEscape,
  panelRef,
  children,
  ...rest
}: Props) {
  const isLarge = isLargeScreen(useBreakpoint());
  const id = useId();
  useCloseOnEscape({ id, open, onEscape });
  const body = <div className="flex min-h-0 flex-1 flex-col">{children}</div>;

  if (!isLarge) {
    if (!open) return null;
    return (
      <div
        {...rest}
        data-docked-panel={id}
        ref={panelRef}
        role="complementary"
        aria-label={label}
        className={cn(
          "fixed bottom-4 z-overlay flex h-[70vh] max-h-[calc(100vh-6rem)] w-[26rem] max-w-[calc(100vw-2rem)] flex-col overflow-hidden rounded-xl border border-border-base bg-surface shadow-2xl sm:h-[75vh]",
          side === "left" ? "left-4" : "right-4",
        )}
      >
        {header}
        {body}
      </div>
    );
  }

  return (
    <RightPanel
      {...rest}
      data-docked-panel={id}
      as="aside"
      aria-label={label}
      side={side}
      open={open}
      width={width}
      onWidthChange={onWidthChange}
      minWidth={minWidth}
      maxWidth={maxWidth}
      reservedWidth={reservedWidth}
      fitToRow={fitToRow}
      contentRef={panelRef}
    >
      {header}
      {body}
    </RightPanel>
  );
}
