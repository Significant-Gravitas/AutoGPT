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
  /** `compact` is the dense neutral style: smaller radius, tighter padding,
   *  sans title. */
  variant?: DialogVariant;
  styling?: CSSProperties;
  className?: string;
  /** Below lg (the drawer), move focus into the dialog when it opens, as the
   *  modal above lg always does. Off by default: vaul's drawer leaves focus
   *  where it was. */
  autoFocus?: boolean;

  forceOpen?: boolean;
  onClose?: (() => void) | undefined;
  /** Element to return focus to when all captured openers have unmounted. */
  getFallbackOpener?: () => HTMLElement | null;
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
  styling,
  className,
  autoFocus = false,

  forceOpen = false,
  onClose,
  getFallbackOpener,
  controlled,
}: Props) {
  const config = useDialogInternal({
    controlled,
    forceOpen,
    getFallbackOpener,
  });

  return (
    <DialogCtx.Provider
      value={{
        title: title || "",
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
          autoFocus={autoFocus}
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
