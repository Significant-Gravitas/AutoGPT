import type { ReactNode } from "react";
import { cn } from "@/lib/utils";

interface Props {
  labelledBy: string;
  main: ReactNode;
  /** The work behind the ask, beside it from 580 px of Home's width. */
  work?: ReactNode;
  /** Below 580 px the work stacks under the ask, as on a decision card,
   *  instead of being hidden ("Open in chat" leads to it then). */
  stackWork?: boolean;
  /** An answer from this card is on its way. */
  isBusy?: boolean;
  className?: string;
}

/** One card: the ask on the left, the work behind it on the right. */
export function CardShell({
  labelledBy,
  main,
  work,
  stackWork = false,
  isBusy,
  className,
}: Props) {
  return (
    <article
      aria-labelledby={labelledBy}
      aria-busy={isBusy || undefined}
      className={cn(
        "relative z-raised overflow-hidden rounded-3xl bg-surface smooth-shadow-ring-sm",
        work &&
          "@min-[580px]:grid @min-[580px]:min-h-72 @min-[580px]:grid-cols-2 @min-[780px]:grid-cols-[10fr_11fr]",
        className,
      )}
    >
      <div className="flex min-w-0 flex-col p-5 @min-[580px]:px-6 @min-[580px]:pt-6 @min-[580px]:pb-4">
        {main}
      </div>
      {work ? (
        <div
          data-slot="card-work"
          className={cn(
            "min-w-0 bg-surface-muted @min-[580px]:block @min-[580px]:border-l @min-[580px]:border-separator @min-[580px]:p-6",
            stackWork
              ? "block border-t border-separator p-5 @min-[580px]:border-t-0"
              : "hidden",
          )}
        >
          {work}
        </div>
      ) : null}
    </article>
  );
}
