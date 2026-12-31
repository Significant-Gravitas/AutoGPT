import type { ReactNode } from "react";

// happy-dom can't render Radix Dialog portals: an open dialog's body renders
// inline, a closed one shows nothing.
export function MockDialog({
  children,
  controlled,
  title,
}: {
  children: ReactNode;
  controlled?: { isOpen: boolean };
  title?: ReactNode;
}) {
  if (controlled && !controlled.isOpen) return null;
  return (
    <div role="dialog">
      <h2>{title}</h2>
      {children}
    </div>
  );
}
function MockDialogPart({ children }: { children: ReactNode }) {
  return <>{children}</>;
}
MockDialog.Content = MockDialogPart;
MockDialog.Footer = MockDialogPart;
