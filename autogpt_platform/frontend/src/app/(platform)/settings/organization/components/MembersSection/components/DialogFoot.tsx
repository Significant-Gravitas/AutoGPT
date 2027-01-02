import type { ReactNode } from "react";

interface Props {
  children: ReactNode;
}

// The last line of a dialog with a long list, and its buttons. On a phone the
// list is longer than the screen and scrolls under them.
export function DialogFoot({ children }: Props) {
  return (
    <div className="sticky bottom-0 flex flex-col gap-3 bg-surface pt-4 lg:static lg:gap-6 lg:pt-3">
      {children}
    </div>
  );
}
