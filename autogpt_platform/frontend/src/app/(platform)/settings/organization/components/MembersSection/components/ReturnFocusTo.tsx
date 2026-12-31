"use client";

import { useEffect } from "react";

interface Props {
  elementId: string;
}

// For a dialog opened from a panel that closed for it: the button that opened
// it is gone, so its focus goes to the row the panel was opened from. Rendered
// in the dialog's content, which goes when the dialog has closed.
export function ReturnFocusTo({ elementId }: Props) {
  useEffect(() => {
    return () => {
      // After the dialog's own try, which finds no button left.
      setTimeout(() => {
        const focused = document.activeElement;
        if (!focused || focused === document.body)
          document.getElementById(elementId)?.focus({ preventScroll: true });
      }, 0);
    };
  }, [elementId]);
  return null;
}
