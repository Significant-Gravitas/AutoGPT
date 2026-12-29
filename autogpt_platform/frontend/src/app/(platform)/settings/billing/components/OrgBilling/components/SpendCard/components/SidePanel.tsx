import type { ReactNode } from "react";

import {
  Sheet,
  SheetContent,
  SheetTitle,
} from "@/components/molecules/Sheet/Sheet";
import { useIsMobile } from "@/hooks/use-mobile";

interface Props {
  isOpen: boolean;
  onClose: () => void;
  // As the panel gives the focus back.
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
        onCloseAutoFocus={onClosed}
        className={
          isMobile
            ? "max-h-[85dvh] overflow-y-auto"
            : "w-full overflow-y-auto sm:max-w-md"
        }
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
