import type { ReactNode } from "react";

interface Props {
  children: ReactNode;
}

/** The buttons under a form longer than its page or dialog, always in view. */
export function PinnedFoot({ children }: Props) {
  return (
    <div className="sticky bottom-0 -mx-1 -my-3 bg-surface px-1 py-3">
      {children}
    </div>
  );
}
