import { CSSProperties, createContext, useContext } from "react";

export function useDialogCtx() {
  const modalContext = useContext(DialogCtx);

  return modalContext;
}

export type DialogVariant = "default" | "compact";

export interface DialogCtx {
  title: React.ReactNode;
  screenReaderTitle: string;
  variant: DialogVariant;
  handleOpen: () => void;
  handleClose: () => void;
  handleCloseAutoFocus: (event: Event) => void;
  isOpen: boolean;
  isForceOpen: boolean;
  isLargeScreen: boolean;
  setContentMounted: (isMounted: boolean) => void;
  styling: CSSProperties | undefined;
  className?: string;
}

export const DialogCtx = createContext<DialogCtx>({
  title: "",
  screenReaderTitle: "Dialog",
  variant: "default",
  isOpen: false,
  isForceOpen: false,
  isLargeScreen: true,
  setContentMounted: () => undefined,
  handleOpen: () => undefined,
  handleClose: () => undefined,
  handleCloseAutoFocus: () => undefined,
  styling: {},
});
