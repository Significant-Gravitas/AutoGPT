"use client";

import { ReachMessages } from "@/components/molecules/Toast/components/MessageLayer/ReachMessages";
import * as Dialog from "@radix-ui/react-dialog";
import { PropsWithChildren, useLayoutEffect, useRef } from "react";
import { getOpeners, returnFocus } from "../Dialog/helpers";

interface Props extends PropsWithChildren {
  title: string;
  onClose: () => void;
}

export function FullscreenDialog({ title, onClose, children }: Props) {
  const openersRef = useRef<HTMLElement[]>([]);

  // Runs before Dialog.Portal mounts its content (and any autoFocus field inside it).
  useLayoutEffect(() => {
    openersRef.current = getOpeners();
  }, []);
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
          onCloseAutoFocus={(event) => {
            returnFocus(openersRef.current, event);
            openersRef.current = [];
          }}
        >
          <ReachMessages />
          <Dialog.Title data-slot="fullscreen-dialog-title" className="sr-only">
            {title}
          </Dialog.Title>
          {children}
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  );
}
