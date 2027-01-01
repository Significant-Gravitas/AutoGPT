"use client";
import * as RXDialog from "@radix-ui/react-dialog";
import { CSSProperties, PropsWithChildren } from "react";
import { Drawer } from "vaul";

import { BaseContent } from "./components/BaseContent";
import { BaseFooter } from "./components/BaseFooter";
import { BaseTrigger } from "./components/BaseTrigger";
import { DialogCtx, DialogVariant, useDialogCtx } from "./useDialogCtx";
import { useDialogInternal } from "./useDialogInternal";

interface Props extends PropsWithChildren {
  title?: React.ReactNode;
  /** Names a dialog that shows no title. */
  screenReaderTitle?: string;
  /** `compact` is the dense neutral style: smaller radius, tighter padding,
   *  sans title. */
  variant?: DialogVariant;
  styling?: CSSProperties;
  className?: string;

  forceOpen?: boolean;
  /** Off while something in it is under way and `set` ignores closing: a drawer
   * that was swiped away would hang where the finger let go. */
  isDismissible?: boolean;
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
  screenReaderTitle = "Dialog",
  variant = "default",
  styling,
  className,

  forceOpen = false,
  isDismissible = true,
  onClose,
  controlled,
}: Props) {
  const config = useDialogInternal({ controlled, forceOpen });

  return (
    <DialogCtx.Provider
      value={{
        title: title || "",
        screenReaderTitle,
        variant,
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
          // Held open, it can't be swiped away either: vaul would leave it
          // where the finger let go.
          dismissible={!forceOpen && isDismissible}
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
