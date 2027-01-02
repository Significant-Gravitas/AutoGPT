"use client";

import { useState, type ComponentProps } from "react";

import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { Dialog } from "@/components/molecules/Dialog/Dialog";
import { getOpeners, returnFocus } from "@/components/molecules/Dialog/helpers";
import {
  Sheet,
  SheetContent,
  SheetTitle,
} from "@/components/molecules/Sheet/Sheet";
import { isLargeScreen, useBreakpoint } from "@/lib/hooks/useBreakpoint";

import { ExpertConnections } from "./ExpertConnections";

interface Props extends Omit<
  ComponentProps<typeof ExpertConnections>,
  "isShown"
> {
  isOpen: boolean;
  onClose: () => void;
}

/** "What can Quinn use?": from the side on a computer, from the bottom on a
 *  phone. Mounted afresh for each opening. */
export function ExpertConnectionsSheet({ isOpen, onClose, ...props }: Props) {
  const isLargeNow = isLargeScreen(useBreakpoint());
  const [isLarge] = useState(isLargeNow);
  const [openers] = useState(getOpeners);
  const { expert, canChoose } = props;
  const title = canChoose
    ? `What can ${expert.name} use?`
    : `What ${expert.name} can use`;

  function handleOpenChange(open: boolean) {
    if (!open) onClose();
  }

  const content = (
    <div className="flex flex-col gap-6">
      <ExpertConnections {...props} isShown={isOpen} />
      {canChoose ? (
        <div className="sticky bottom-0 flex flex-col bg-surface pt-3 sm:items-end lg:static lg:pt-0">
          <Button onClick={onClose}>Done</Button>
        </div>
      ) : null}
    </div>
  );

  if (!isLarge)
    return (
      <Dialog title={title} controlled={{ isOpen, set: handleOpenChange }}>
        <Dialog.Content>{content}</Dialog.Content>
      </Dialog>
    );

  return (
    <Sheet open={isOpen} onOpenChange={handleOpenChange}>
      <SheetContent
        aria-describedby={undefined}
        className="w-full overflow-y-auto sm:max-w-md"
        onCloseAutoFocus={(event) => returnFocus(openers, event)}
      >
        <SheetTitle asChild>
          <Text
            as="h2"
            variant="h5"
            className="mr-8 mb-3 [overflow-wrap:anywhere]"
          >
            {title}
          </Text>
        </SheetTitle>
        {content}
      </SheetContent>
    </Sheet>
  );
}
