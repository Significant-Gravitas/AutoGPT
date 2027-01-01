import { cn } from "@/lib/utils";

interface Props {
  /** Where it sits, and the ring in the colour behind it. */
  className: string;
}

/** Something waits for the person's answer. What it sits on says so in words
 *  for those who can't see it. */
export function WaitingDot({ className }: Props) {
  return (
    <span
      aria-hidden
      data-slot="waiting-dot"
      className={cn(
        "absolute size-2.5 rounded-full bg-orange ring-2",
        className,
      )}
    />
  );
}
