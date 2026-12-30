import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { cn } from "@/lib/utils";

interface Props {
  className?: string;
}

/** The task card's shape while the task loads. */
export function ExpertTaskCardSkeleton({ className }: Props) {
  return (
    <div
      role="status"
      aria-label="Loading the task"
      data-testid="expert-task-card-loading"
      className={cn(
        "flex w-full max-w-xl flex-col gap-4 rounded-2xl bg-surface p-4 smooth-shadow-ring-sm",
        className,
      )}
    >
      <div className="flex items-center gap-3">
        <Skeleton motion="still" className="size-9 shrink-0 rounded-full" />
        <div className="flex min-w-0 flex-1 flex-col gap-2">
          <Skeleton motion="still" className="h-4 w-3/5" />
          <Skeleton motion="still" className="h-3 w-2/5" />
        </div>
      </div>
      <div className="grid grid-cols-4 gap-1.5">
        {[0, 1, 2, 3].map((index) => (
          <div key={index} className="flex flex-col gap-1.5">
            <Skeleton motion="still" className="h-1 rounded-pill" />
            <Skeleton motion="still" className="h-3 w-3/4" />
          </div>
        ))}
      </div>
      <div className="flex flex-col gap-2 border-t border-separator pt-3">
        <Skeleton motion="still" className="h-4 w-1/2" />
      </div>
    </div>
  );
}
