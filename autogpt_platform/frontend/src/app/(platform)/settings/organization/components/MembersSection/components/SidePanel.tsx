"use client";

import { useState, type ReactNode } from "react";

import { Text } from "@/components/atoms/Text/Text";
import { Dialog } from "@/components/molecules/Dialog/Dialog";
import { getOpeners, returnFocus } from "@/components/molecules/Dialog/helpers";
import {
  Sheet,
  SheetContent,
  SheetDescription,
  SheetTitle,
} from "@/components/molecules/Sheet/Sheet";
import { isLargeScreen, useBreakpoint } from "@/lib/hooks/useBreakpoint";

interface Props {
  isOpen: boolean;
  onClose: () => void;
  /** It can't be left just now. */
  isHeldOpen?: boolean;
  picture?: ReactNode;
  title: string;
  detail?: string;
  children: ReactNode;
}

// From the right on a computer, from the bottom on a phone. Mounted afresh for
// each opening: it keeps the form it opened with, so that resizing the window
// loses nothing that was chosen in it.
export function SidePanel({
  isOpen,
  onClose,
  isHeldOpen = false,
  picture,
  title,
  detail,
  children,
}: Props) {
  const isLargeNow = isLargeScreen(useBreakpoint());
  const [isLarge] = useState(isLargeNow);
  // Radix gives focus back only to a trigger of its own; the drawer sees to it
  // itself.
  const [openers] = useState(getOpeners);

  function handleOpenChange(open: boolean) {
    if (!open && !isHeldOpen) onClose();
  }

  const content = <div className="flex flex-col gap-5">{children}</div>;
  const heading = (
    <span className="flex min-w-0 items-center gap-3 pr-8 text-left">
      {picture}
      <span className="flex min-w-0 flex-col gap-0.5">
        <Text variant="h5" as="span" className="[overflow-wrap:anywhere]">
          {title}
        </Text>
        {detail ? (
          <Text
            variant="small"
            as="span"
            tone="muted"
            className="[overflow-wrap:anywhere]"
          >
            {detail}
          </Text>
        ) : null}
      </span>
    </span>
  );

  if (!isLarge)
    return (
      <Dialog
        title={heading}
        forceOpen={isOpen && isHeldOpen}
        controlled={{ isOpen, set: handleOpenChange }}
      >
        <Dialog.Content>{content}</Dialog.Content>
      </Dialog>
    );

  return (
    <Sheet open={isOpen} onOpenChange={handleOpenChange}>
      <SheetContent
        className="w-full overflow-y-auto sm:max-w-md"
        {...(detail ? null : { "aria-describedby": undefined })}
        onCloseAutoFocus={(event) => returnFocus(openers, event)}
      >
        <SheetTitle className="sr-only">{title}</SheetTitle>
        {detail ? (
          <SheetDescription className="sr-only">{detail}</SheetDescription>
        ) : null}
        <div aria-hidden className="pb-5">
          {heading}
        </div>
        {content}
      </SheetContent>
    </Sheet>
  );
}
