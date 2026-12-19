"use client";
import * as RXDialog from "@radix-ui/react-dialog";
import { CSSProperties, PropsWithChildren } from "react";
import { Drawer } from "vaul";

import { BaseContent } from "./components/BaseContent";
import { BaseFooter } from "./components/BaseFooter";
import { BaseTrigger } from "./components/BaseTrigger";
import {
  DialogCtx,
  DialogSize,
  DialogVariant,
  useDialogCtx,
} from "./useDialogCtx";
import { useDialogInternal } from "./useDialogInternal";

interface Props extends PropsWithChildren {
  title?: React.ReactNode;
  /** `compact` is the dense neutral style: smaller radius, tighter padding,
   *  sans title. */
  variant?: DialogVariant;
  /** The modal's max-width above lg: `sm` 28rem, `md` 30rem, `lg` 32rem,
   *  `xl` 37.5rem, `2xl` 40rem. Without it, 60vw. Set width with this, never
   *  `styling` or `className`. */
  size?: DialogSize;
  styling?: CSSProperties;
  className?: string;

  forceOpen?: boolean;
  onClose?: (() => void) | undefined;
  controlled?: {
    isOpen: boolean;
    set: (open: boolean) => Promise<void> | void;
  };
}

Dialog.Trigger = BaseTrigger;
Dialog.Content = BaseContent;
Dialog.Footer = BaseFooter;

function Dialog({
  children,
  title,
  variant = "default",
  size,
  styling,
  className,

  forceOpen = false,
  onClose,
  controlled,
}: Props) {
  const config = useDialogInternal({ controlled, forceOpen });

  return (
    <DialogCtx.Provider
      value={{
        title: title || "",
        variant,
        size,
        styling,
        className,

        isOpen: config.isOpen,
        isForceOpen: forceOpen,
        isLargeScreen: config.isLgScreenUp,
        setContentMounted: config.setIsContentMounted,
        handleOpen: config.handleOpen,
        handleClose: async () => {
          await config.handleClose();
          onClose?.();
        },
        handleCloseAutoFocus: config.handleCloseAutoFocus,
      }}
    >
      {config.isLgScreenUp ? (
        <RXDialog.Root
          open={config.isOpen}
          onOpenChange={(open) => {
            if (!open && !forceOpen) {
              config.handleClose();
              onClose?.();
            }
          }}
        >
          {children}
        </RXDialog.Root>
      ) : (
        <Drawer.Root
          shouldScaleBackground
          // vaul's default leaves focus on the page behind the drawer, where
          // Tab walks controls hidden from screen readers. The drawer takes
          // focus as the modal above lg does, and Radix keeps it there.
          autoFocus
          open={config.isOpen}
          onOpenChange={(open) => {
            if (!open && !forceOpen) {
              config.handleClose();
              onClose?.();
            }
          }}
        >
          {children}
        </Drawer.Root>
      )}
    </DialogCtx.Provider>
  );
}

export { Dialog, useDialogCtx };
