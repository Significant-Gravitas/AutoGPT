"use client";

import { Text } from "@/components/atoms/Text/Text";
import { Dialog } from "@/components/molecules/Dialog/Dialog";
import { useReturnFocus } from "@/components/molecules/Dialog/useReturnFocus";
import { Sheet, SheetContent } from "@/components/molecules/Sheet/Sheet";
import { useBreakpoint } from "@/lib/hooks/useBreakpoint";
import { DialogTitle } from "@radix-ui/react-dialog";
import { type ReactNode, useEffect, useState } from "react";

/** Takes the focus when a panel closes and what opened it is gone. */
export const PAGE_HEADER_ID = "team-customers-header";

interface Props {
  title: string;
  /** Beside the title on a computer; a phone has no room for it. */
  mark?: ReactNode;
  /** After the title. */
  badge?: ReactNode;
  subtitle?: ReactNode;
  /** The panel that sets a customer up: a full page on a phone. */
  isWide?: boolean;
  onClose: () => void;
  children: ReactNode;
}

/** The panel beside the list: from the right on a computer, from the bottom
 * on a phone. */
export function CustomerPanel({
  title,
  mark,
  badge,
  subtitle,
  isWide = false,
  onClose,
  children,
}: Props) {
  const breakpoint = useBreakpoint();
  // Kept while it is open: the other kind would lose what is typed in it.
  const [isPhone] = useState(breakpoint === "base" || breakpoint === "sm");

  const { handleCloseAutoFocus } = useReturnFocus(true, false);

  // The row that opened it goes with a setup that is canceled or given. Only
  // after the sheet or the dialog had its turn to give the focus back.
  useEffect(
    () => () => {
      window.setTimeout(focusHeaderIfLost, 100);
    },
    [],
  );

  function handleOpenChange(open: boolean) {
    if (!open) onClose();
  }

  if (isPhone) {
    return (
      <Dialog
        title={<span className="ph-no-capture">{title}</span>}
        className={isWide ? "h-dvh max-h-dvh" : undefined}
        controlled={{ isOpen: true, set: handleOpenChange }}
      >
        <Dialog.Content>
          <div className="ph-no-capture flex flex-col gap-4 px-1 pb-4">
            {badge || subtitle ? (
              <div className="flex flex-wrap items-center gap-2">
                {badge}
                {subtitle}
              </div>
            ) : null}
            {children}
          </div>
        </Dialog.Content>
      </Dialog>
    );
  }

  return (
    <Sheet open onOpenChange={handleOpenChange}>
      <SheetContent
        aria-describedby={undefined}
        onCloseAutoFocus={handleCloseAutoFocus}
        className={
          isWide
            ? "flex w-[34rem] max-w-full flex-col sm:max-w-[34rem]"
            : "flex w-[30rem] max-w-full flex-col sm:max-w-[30rem]"
        }
      >
        {/* Keeps the customer's address out of what clicks and replays record. */}
        <div className="ph-no-capture flex min-h-0 flex-1 flex-col gap-5">
          <div className="flex shrink-0 items-center gap-3 pr-8">
            {mark}
            <div className="flex min-w-0 flex-1 flex-col">
              <div className="flex flex-wrap items-center gap-2">
                <DialogTitle asChild>
                  <Text variant="h5" as="h2" className="break-words">
                    {title}
                  </Text>
                </DialogTitle>
                {badge}
              </div>
              {subtitle}
            </div>
          </div>
          <div className="-mx-6 flex min-h-0 flex-1 flex-col gap-5 overflow-y-auto px-6">
            {children}
          </div>
        </div>
      </SheetContent>
    </Sheet>
  );
}

function focusHeaderIfLost() {
  if (document.activeElement !== document.body) return;
  document.getElementById(PAGE_HEADER_ID)?.focus({ preventScroll: true });
}
