import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";

/** Grey bars in the shape of the page: its header, its tabs, its two boxes. */
export function TeamPlaceSkeleton() {
  return (
    <div data-testid="team-place-loading" className="flex flex-col gap-5">
      <div className="flex items-start gap-3">
        <Skeleton className="size-10 shrink-0 rounded-md" />
        <div className="flex flex-1 flex-col gap-2.5 pt-1">
          <Skeleton className="h-6 w-32" />
          <Skeleton className="h-4 w-52" />
        </div>
      </div>
      <div className="flex gap-5 border-b border-separator pb-3">
        <Skeleton className="h-4 w-14" />
        <Skeleton className="h-4 w-20" />
        <Skeleton className="h-4 w-16" />
      </div>
      <div className="grid items-start gap-4 lg:grid-cols-[minmax(0,1fr)_minmax(0,26rem)] lg:gap-6">
        <BoxSkeleton />
        <BoxSkeleton />
      </div>
    </div>
  );
}

function BoxSkeleton() {
  return (
    <div className="flex flex-col gap-4 rounded-2xl border border-border-base bg-surface p-4">
      <div className="flex items-center gap-2.5">
        <Skeleton className="size-8 shrink-0 rounded-full" />
        <div className="flex flex-1 flex-col gap-2">
          <Skeleton className="h-4 w-24" />
          <Skeleton className="h-3 w-44" />
        </div>
      </div>
      <RowsSkeleton />
    </div>
  );
}

export function RowsSkeleton() {
  return (
    <div className="flex flex-col divide-y divide-separator rounded-lg border border-separator bg-surface">
      {[0, 1, 2].map((row) => (
        <div key={row} className="flex items-center gap-3 px-4 py-3">
          <Skeleton className="size-8 shrink-0 rounded-full" />
          <div className="flex flex-1 flex-col gap-2">
            <Skeleton className="h-3.5 w-3/5" />
            <Skeleton className="h-3 w-1/4" />
          </div>
        </div>
      ))}
    </div>
  );
}
