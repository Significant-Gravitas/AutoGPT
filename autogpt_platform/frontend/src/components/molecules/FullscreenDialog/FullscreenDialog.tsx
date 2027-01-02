"use client";

import * as Dialog from "@radix-ui/react-dialog";
import { PropsWithChildren } from "react";
import { useReturnFocus } from "../Dialog/useReturnFocus";

interface Props extends PropsWithChildren {
  title: string;
  onClose: () => void;
}

export function FullscreenDialog({ title, onClose, children }: Props) {
  const { handleCloseAutoFocus } = useReturnFocus(true, false);

  return (
    <Dialog.Root
      open
      onOpenChange={(open) => {
        if (!open) onClose();
      }}
    >
      <Dialog.Portal>
        <Dialog.Overlay
          data-slot="fullscreen-dialog-overlay"
          className="fixed inset-0 z-overlay bg-canvas"
        />
        <Dialog.Content
          data-slot="fullscreen-dialog-popup"
          className="fixed inset-0 z-overlay flex flex-col bg-canvas"
          aria-describedby={undefined}
          onCloseAutoFocus={handleCloseAutoFocus}
        >
          <Dialog.Title data-slot="fullscreen-dialog-title" className="sr-only">
            {title}
          </Dialog.Title>
          {children}
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  );
}
