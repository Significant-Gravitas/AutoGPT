"use client";

import { Text } from "@/components/atoms/Text/Text";
import { Dialog } from "@/components/molecules/Dialog/Dialog";
import { Sheet, SheetContent } from "@/components/molecules/Sheet/Sheet";
import { useBreakpoint } from "@/lib/hooks/useBreakpoint";
import { DialogTitle } from "@radix-ui/react-dialog";
import { type ReactNode, useState } from "react";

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
        className={
          isWide
            ? "w-[34rem] max-w-full overflow-y-auto sm:max-w-[34rem]"
            : "w-[30rem] max-w-full overflow-y-auto sm:max-w-[30rem]"
        }
      >
        {/* Keeps the customer's address out of what clicks and replays record. */}
        <div className="ph-no-capture flex flex-col gap-5">
          <div className="flex items-center gap-3 pr-8">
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
          {children}
        </div>
      </SheetContent>
    </Sheet>
  );
}
