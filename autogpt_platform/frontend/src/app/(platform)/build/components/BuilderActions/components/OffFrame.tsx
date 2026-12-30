import { forwardRef, type ComponentPropsWithoutRef } from "react";

interface Props extends ComponentPropsWithoutRef<"span"> {
  isOff: boolean;
}

// Around a toolbar button, for its tooltip: one that is off takes no pointer
// and no focus, so the frame does, and the reason can be read. The button
// inside stays the same one.
export const OffFrame = forwardRef<HTMLSpanElement, Props>(function OffFrame(
  { isOff, ...props },
  ref,
) {
  return (
    <span
      ref={ref}
      className="flex"
      tabIndex={isOff ? 0 : undefined}
      {...props}
    />
  );
});
