import type { ReactNode } from "react";
import { cn } from "@/lib/utils";

interface Props {
  labelledBy: string;
  main: ReactNode;
  /** The work behind the ask. Hidden below 580 px of Home's width, where
   *  "Open in chat" leads to it instead. */
  work?: ReactNode;
  /** An answer from this card is on its way. */
  isBusy?: boolean;
  className?: string;
}

/** One card: the ask on the left, the work behind it on the right. */
export function CardShell({
  labelledBy,
  main,
  work,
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
          className="hidden min-w-0 border-l border-separator bg-surface-muted p-6 @min-[580px]:block"
        >
          {work}
        </div>
      ) : null}
    </article>
  );
}
