import { PropsWithChildren, useEffect } from "react";

import { useDialogCtx } from "../useDialogCtx";
import { DialogWrap } from "./DialogWrap";
import { DrawerWrap } from "./DrawerWrap";

type Props = PropsWithChildren;

export function BaseContent({ children }: Props) {
  const ctx = useDialogCtx();
  const presence = <ContentPresence onChange={ctx.setContentMounted} />;

  return ctx.isLargeScreen ? (
    <DialogWrap {...ctx}>
      {presence}
      {children}
    </DialogWrap>
  ) : (
    <DrawerWrap {...ctx}>
      {presence}
      {children}
    </DrawerWrap>
  );
}

interface PresenceProps {
  onChange: (isMounted: boolean) => void;
}

// Rendered inside the modal's or drawer's content, which stays mounted until
// its closing animation ends, so the dialog knows when it has finished closing
function ContentPresence({ onChange }: PresenceProps) {
  useEffect(() => {
    onChange(true);
    return () => onChange(false);
  }, [onChange]);
  return null;
}
