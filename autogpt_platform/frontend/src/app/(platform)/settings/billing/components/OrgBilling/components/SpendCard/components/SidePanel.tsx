import { useRef, type ReactNode } from "react";

import {
  Sheet,
  SheetContent,
  SheetTitle,
} from "@/components/molecules/Sheet/Sheet";
import { useIsMobile } from "@/hooks/use-mobile";

interface Props {
  isOpen: boolean;
  onClose: () => void;
  // Before the panel gives the focus back to what opened it, unless the event's
  // default is prevented.
  onClosed: (event: Event) => void;
  above: ReactNode;
  heading: ReactNode;
  children: ReactNode;
}

// From the right on a computer, from the bottom on a phone.
export function SidePanel({
  isOpen,
  onClose,
  onClosed,
  above,
  heading,
  children,
}: Props) {
  const isMobile = useIsMobile();
  // The sheet only knows a trigger of its own, and the rows aren't one.
  const openedFrom = useRef<Element | null>(null);

  return (
    <Sheet
      open={isOpen}
      onOpenChange={(open) => {
        if (!open) onClose();
      }}
    >
      <SheetContent
        side={isMobile ? "bottom" : "right"}
        aria-describedby={undefined}
        onOpenAutoFocus={() => {
          openedFrom.current = document.activeElement;
        }}
        onCloseAutoFocus={(event) => {
          onClosed(event);
          if (event.defaultPrevented) return;
          event.preventDefault();
          if (openedFrom.current instanceof HTMLElement)
            openedFrom.current.focus({ preventScroll: true });
        }}
        className={isMobile ? undefined : "w-full overflow-y-auto sm:max-w-md"}
      >
        {above}
        <SheetTitle asChild>
          <div className="pr-8">{heading}</div>
        </SheetTitle>
        {children}
      </SheetContent>
    </Sheet>
  );
}
