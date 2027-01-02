import { cn } from "@/lib/utils";

const RINGS = {
  canvas: "ring-canvas",
  shell: "ring-shell",
  surface: "ring-surface",
};

interface Props {
  /** What lies behind it, which its ring sets it off from. */
  on: keyof typeof RINGS;
  /** Where it sits. */
  className: string;
}

/** Something waits for the person. What it sits on says so in words for those
 *  who can't see it. */
export function WaitingDot({ on, className }: Props) {
  return (
    <span
      aria-hidden
      data-slot="waiting-dot"
      className={cn(
        "absolute size-2.5 rounded-full bg-orange ring-2",
        RINGS[on],
        className,
      )}
    />
  );
}
